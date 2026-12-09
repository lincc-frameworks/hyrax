"""Tests for PubSubStreamDataset's batching, decoding and acknowledgement.

A FakeSubscriber stands in for google.cloud.pubsub_v1.SubscriberClient so the tests never
touch Google Cloud. Its ``pull`` hands out queued messages and then raises
``DeadlineExceeded`` (a quiet topic); an ``on_exhausted`` hook lets a test stop the stream.
"""

import json
from types import SimpleNamespace

import pytest
from google.api_core.exceptions import DeadlineExceeded

import hyrax
from hyrax.datasets.pubsub_stream_dataset import PubSubStreamDataset


def _received(ack_id, payload):
    """Build a stand-in for a Pub/Sub ReceivedMessage carrying a JSON payload."""
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return SimpleNamespace(ack_id=ack_id, message=SimpleNamespace(data=data))


class FakeSubscriber:
    """Hands out queued messages, then raises DeadlineExceeded on every later pull."""

    def __init__(self, messages, on_exhausted=None):
        self._messages = list(messages)
        self._on_exhausted = on_exhausted
        self.acked = []
        self.nacked = []
        self.close_count = 0

    def pull(self, subscription, max_messages, timeout):
        """Drain up to max_messages queued messages."""
        if not self._messages:
            if self._on_exhausted is not None:
                self._on_exhausted()
            raise DeadlineExceeded("no messages")
        drained, self._messages = self._messages[:max_messages], self._messages[max_messages:]
        return SimpleNamespace(received_messages=drained)

    def acknowledge(self, subscription, ack_ids):
        """Record an acknowledged batch."""
        self.acked.append(list(ack_ids))

    def modify_ack_deadline(self, subscription, ack_ids, ack_deadline_seconds):
        """Record a nack (ack deadline of zero)."""
        assert ack_deadline_seconds == 0
        self.nacked.append(list(ack_ids))

    def close(self):
        """Record the close."""
        self.close_count += 1


def _make_dataset(monkeypatch, messages, batch_size=2):
    """Build a PubSubStreamDataset wired to a FakeSubscriber that stops when drained."""
    h = hyrax.Hyrax()
    h.config["data_loader"]["batch_size"] = batch_size
    ds_config = h.config["data_set"]["PubSubStreamDataset"]
    ds_config["topic_name"] = "alerts"
    ds_config["topic_projectid"] = "broker-project"
    ds_config["user_projectid"] = "my-project"

    dataset = PubSubStreamDataset(h.config)
    client = FakeSubscriber(messages, on_exhausted=dataset.stop)
    monkeypatch.setattr(dataset, "_make_client", lambda: client)
    return dataset, client


def test_paths_and_default_subscription_name(monkeypatch):
    """The topic lives in the topic project, the subscription in the user's project."""
    dataset, _ = _make_dataset(monkeypatch, [])
    assert dataset.topic_path == "projects/broker-project/topics/alerts"
    assert dataset.subscription_path == "projects/my-project/subscriptions/hyrax-alerts"


def test_requires_topic_and_project():
    """The `false` sentinel for a required key raises a clear error."""
    h = hyrax.Hyrax()
    with pytest.raises(ValueError, match="topic_name"):
        PubSubStreamDataset(h.config)
    h.config["data_set"]["PubSubStreamDataset"]["topic_name"] = "alerts"
    with pytest.raises(ValueError, match="user_projectid"):
        PubSubStreamDataset(h.config)


def test_batches_decode_and_ack_after_processing(monkeypatch):
    """Messages come out as flat dicts in batch_size chunks, acked once consumed."""
    messages = [_received(f"ack{i}", {"object_id": str(i)}) for i in range(3)]
    dataset, client = _make_dataset(monkeypatch, messages)

    iterator = iter(dataset)
    first = next(iterator)
    assert first == [{"object_id": "0"}, {"object_id": "1"}]
    assert client.acked == []  # not acked until the caller comes back for more

    rest = list(iterator)
    assert rest == [[{"object_id": "2"}]]
    assert client.acked == [["ack0", "ack1"], ["ack2"]]
    assert client.nacked == []
    assert client.close_count == 1


def test_close_mid_batch_nacks_instead_of_acking(monkeypatch):
    """A batch the caller never finished is handed back to Pub/Sub, not acknowledged."""
    messages = [_received(f"ack{i}", {"object_id": str(i)}) for i in range(2)]
    dataset, client = _make_dataset(monkeypatch, messages)

    iterator = iter(dataset)
    next(iterator)
    dataset.close()
    dataset.close()  # idempotent

    assert client.acked == []
    assert client.nacked == [["ack0", "ack1"]]
    assert client.close_count == 1
    assert list(iterator) == []


def test_undecodable_message_is_skipped_but_acked(monkeypatch):
    """A bad payload is dropped from the batch and still acked so it is not redelivered."""
    messages = [_received("bad", b"not json"), _received("good", {"object_id": "1"})]
    dataset, client = _make_dataset(monkeypatch, messages)

    assert list(dataset) == [[{"object_id": "1"}]]
    assert client.acked == [["bad", "good"]]


def test_no_length(monkeypatch):
    """A live stream has no length."""
    dataset, _ = _make_dataset(monkeypatch, [])
    with pytest.raises(TypeError):
        len(dataset)
