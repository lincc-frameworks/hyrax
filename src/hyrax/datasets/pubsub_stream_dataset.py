"""Streaming dataset that reads JSON messages from a Google Cloud Pub/Sub topic.

:class:`PubSubStreamDataset` is the Pub/Sub sibling of
:class:`~hyrax.datasets.kafka_stream_dataset.KafkaStreamDataset`: an
:class:`torch.utils.data.IterableDataset` with no length that yields latency-bounded
``list[dict]`` batches. A batch is yielded as soon as *either* ``batch_size`` messages
have arrived *or* ``batch_flush_timeout`` seconds have elapsed since its first message.

Topics and subscriptions
------------------------
Pub/Sub clients do not read a topic directly; they read a **subscription** attached to
it. The topic usually lives in someone else's project (e.g. an alert broker), while the
subscription lives in -- and is billed to -- *your* project. On first use this dataset
creates the subscription ``subscription_name`` in ``user_projectid``, attached to
``topic_name`` in ``topic_projectid``. If it already exists it is reused as-is.

A subscription only receives messages published *after* it was created, and it remembers
what has been acknowledged. Re-running with the same ``subscription_name`` resumes where
the last run stopped; a new name starts a fresh subscription.

Like the Kafka stream, this is a **dumb decoder**: :meth:`_decode` returns the parsed
JSON object as a flat ``dict``. Subclass and add ``get_<field>(self, sample)`` methods to
expose fields to :class:`~hyrax.datasets.streaming_data_provider.StreamingDataProvider`:

.. code-block:: python

    class MyAlerts(PubSubStreamDataset):
        def get_object_id(self, sample):
            return str(sample["object_id"])

        def get_image(self, sample):
            return np.asarray(sample["image"], dtype=np.float32)

Messages are acknowledged **after** a batch has been consumed downstream, never before,
so delivery is at-least-once; see :meth:`PubSubStreamDataset.__iter__`.

.. warning::
    The stream uses a single in-process subscriber client, so the loader must run with
    ``num_workers = 0`` (the default applied by ``dist_data_loader``).
"""

import json
import logging
import threading
import time

import torch

from .dataset_registry import HyraxDataset

logger = logging.getLogger(__name__)

# Applied only when this dataset creates the subscription. A pulled message that is not
# acknowledged within this many seconds is redelivered, so it must comfortably exceed the
# time it takes to run one batch through the model. 600 is the maximum Pub/Sub allows.
ACK_DEADLINE_SECONDS = 600

# Pub/Sub rejects a single pull request asking for more than this many messages.
MAX_MESSAGES_PER_PULL = 1000


class PubSubStreamDataset(HyraxDataset, torch.utils.data.IterableDataset):
    """Reads JSON messages from a Google Pub/Sub topic and yields latency-bounded batches."""

    def __init__(self, config: dict, data_location=None):
        ds_config = config["data_set"]["PubSubStreamDataset"]

        self.topic_name = ds_config["topic_name"]
        self.user_projectid = ds_config["user_projectid"]
        self.user_credentials_path = ds_config["user_credentials_path"]

        # These are still the TOML `false` sentinel ("not set") unless the user set them.
        if not self.topic_name:
            raise ValueError("config['data_set']['PubSubStreamDataset']['topic_name'] must be set.")
        if not self.user_projectid:
            raise ValueError("config['data_set']['PubSubStreamDataset']['user_projectid'] must be set.")

        # A topic in your own project is the simple case; default to it.
        self.topic_projectid = ds_config["topic_projectid"] or self.user_projectid
        self.subscription_name = ds_config["subscription_name"] or f"hyrax-{self.topic_name}"

        self.topic_path = f"projects/{self.topic_projectid}/topics/{self.topic_name}"
        self.subscription_path = f"projects/{self.user_projectid}/subscriptions/{self.subscription_name}"

        self.batch_flush_timeout = float(ds_config["batch_flush_timeout"])
        self.ack_after_batch = bool(ds_config["ack_after_batch"])

        # The flush threshold is the configured DataLoader batch size.
        self.batch_size = config["data_loader"]["batch_size"]

        # Set from another thread (or session teardown) to end iteration; see stop().
        self._stop = threading.Event()

        # Single subscriber client, created lazily on first iteration and released by close().
        self._client = None

        # Ack ids of the batch currently out with the caller, i.e. pulled but not yet acked.
        self._pending_ack_ids: list[str] = []

        super().__init__(config, metadata_table=None)

    def stop(self):
        """Signal :meth:`__iter__` to stop iterating.

        This is only a signal. It does **not** release the Pub/Sub connection -- use
        :meth:`close` for that.
        """
        self._stop.set()

    def close(self):
        """Stop iteration and close the subscriber client. Idempotent.

        Deliberately does **not** acknowledge. Closing is reached on failure paths just as
        often as on clean ones, and a batch the caller never finished must be redelivered.
        Instead any outstanding messages are handed straight back to Pub/Sub so the next
        run sees them immediately rather than after the ack deadline expires.
        """
        self._stop.set()
        client, self._client = self._client, None
        if client is None:
            return

        ack_ids, self._pending_ack_ids = self._pending_ack_ids, []
        try:
            if ack_ids:
                # An ack deadline of 0 is how Pub/Sub spells "nack".
                client.modify_ack_deadline(
                    subscription=self.subscription_path, ack_ids=ack_ids, ack_deadline_seconds=0
                )
            client.close()
        except Exception as err:
            # Never let teardown replace the exception that triggered it.
            logger.warning(f"Error closing Pub/Sub subscriber: {err}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False

    def __len__(self):
        """A live stream has no length.

        Defined only so ``HyraxDataset.__init_subclass__`` (which requires a ``__len__``
        attribute) accepts the class. The iterable branch of ``dist_data_loader`` never
        calls it.
        """
        raise TypeError("PubSubStreamDataset is a live stream and has no length.")

    def _make_client(self):
        """Create a subscriber client and make sure the subscription exists.

        Built lazily (not in ``__init__``) because gRPC clients are not safe to fork or
        pickle across DataLoader workers.
        """
        try:
            from google.api_core.exceptions import AlreadyExists
            from google.cloud import pubsub_v1
        except ImportError as err:
            raise ImportError(
                "PubSubStreamDataset requires the 'google-cloud-pubsub' package. "
                "Install it with `pip install google-cloud-pubsub`."
            ) from err

        if self.user_credentials_path:
            client = pubsub_v1.SubscriberClient.from_service_account_file(self.user_credentials_path)
        else:
            # Application Default Credentials, e.g. from `gcloud auth application-default login`.
            client = pubsub_v1.SubscriberClient()

        try:
            client.create_subscription(
                request={
                    "name": self.subscription_path,
                    "topic": self.topic_path,
                    "ack_deadline_seconds": ACK_DEADLINE_SECONDS,
                }
            )
            logger.info(f"Created Pub/Sub subscription {self.subscription_path} on {self.topic_path}")
        except AlreadyExists:
            logger.info(f"Using existing Pub/Sub subscription {self.subscription_path}")

        return client

    def _ensure_client(self):
        """Return the shared subscriber client, creating it on first use."""
        if self._client is None:
            self._client = self._make_client()
        return self._client

    def _decode(self, msg) -> dict:
        """Decode a single Pub/Sub message into a flat ``dict`` via JSON.

        Override this in a subclass for other payload formats (e.g. Avro).

        Parameters
        ----------
        msg : google.pubsub_v1.types.PubsubMessage
            A Pub/Sub message whose ``data`` is JSON bytes. Its ``attributes`` and
            ``message_id`` are also available to subclasses.

        Returns
        -------
        dict
            The parsed JSON object, e.g. ``{"object_id": "...", "image": [...], ...}``.
        """
        data = msg.data.decode("utf-8")
        return json.loads(data)

    def _pull(self, client) -> list:
        """Pull up to ``batch_size`` messages, waiting at most ``batch_flush_timeout``.

        A Pub/Sub pull returns as soon as it has *anything*, often fewer messages than
        asked for, so keep pulling until the batch is full or the flush timeout -- counted
        from the first message of this batch -- runs out.
        """
        from google.api_core.exceptions import DeadlineExceeded

        received: list = []
        deadline = None
        while len(received) < self.batch_size and not self._stop.is_set():
            timeout = self.batch_flush_timeout if deadline is None else deadline - time.monotonic()
            if timeout <= 0:
                break
            try:
                response = client.pull(
                    subscription=self.subscription_path,
                    max_messages=min(self.batch_size - len(received), MAX_MESSAGES_PER_PULL),
                    timeout=timeout,
                )
            except DeadlineExceeded:
                # Nothing arrived in time: the normal outcome on a quiet topic.
                break

            if not response.received_messages:
                break
            if deadline is None:
                deadline = time.monotonic() + self.batch_flush_timeout
            received.extend(response.received_messages)

        return received

    def __iter__(self):
        """Pull from Pub/Sub and yield ``list[dict]`` batches with latency-bounded flushing.

        Messages are acknowledged only after the caller comes back for the next batch.
        Because this is a generator, that resumption *is* the signal that the previous
        batch was fully processed downstream. If the caller raises instead, the generator
        is never resumed, the ack never happens, and Pub/Sub redelivers the batch. That
        makes delivery at-least-once; duplicates after a crash are possible, dropped
        messages are not.
        """
        if self._stop.is_set():
            return

        client = self._ensure_client()

        try:
            while not self._stop.is_set():
                batch: list[dict] = []
                for received in self._pull(client):
                    # Undecodable messages are acked along with the rest of the batch;
                    # leaving them unacked would have Pub/Sub redeliver them forever.
                    self._pending_ack_ids.append(received.ack_id)
                    try:
                        batch.append(self._decode(received.message))
                    except Exception as err:
                        logger.warning(f"Skipping Pub/Sub message that failed to decode: {err}")

                if batch:
                    yield batch

                # Resumed, so the caller is done with that batch and it is safe to ack.
                if self.ack_after_batch:
                    self._acknowledge()
        finally:
            # Routed through close() so this is a no-op when the owner already closed the
            # stream and left this generator suspended.
            self.close()

    def _acknowledge(self):
        """Acknowledge the batch the caller has just finished processing."""
        client = self._client
        ack_ids = self._pending_ack_ids
        if client is None or not ack_ids:
            # Closed while the batch was out: close() already handed it back to Pub/Sub.
            return
        try:
            client.acknowledge(subscription=self.subscription_path, ack_ids=ack_ids)
            self._pending_ack_ids = []
        except Exception as err:
            # Not fatal: worst case the batch is redelivered, the intended failure direction.
            logger.warning(f"Failed to acknowledge Pub/Sub messages: {err}")
