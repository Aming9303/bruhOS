"""Closing the sink dispatcher must not strand flush().

close() enqueues a None sentinel for the worker thread. The worker
consumed it without calling task_done(), so the queue's unfinished-task
count never reached zero and any flush() after close() waited for its
full timeout (or forever, with no timeout) even though every episode
had already been delivered.
"""

from bruhos.trace import SinkDispatcher


def test_flush_after_close_returns():
    dispatcher = SinkDispatcher([])
    dispatcher.close()
    assert dispatcher.flush(2)


def test_close_is_idempotent_and_flush_still_returns():
    dispatcher = SinkDispatcher([])
    dispatcher.close()
    dispatcher.close()
    assert dispatcher.flush(2)
