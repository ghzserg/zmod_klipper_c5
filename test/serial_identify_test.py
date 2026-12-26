# Проверка переподключения MCU с реальным reactor и подменой транспорта.
# This file may be distributed under the terms of the GNU GPLv3 license.
import logging
import pathlib
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'klippy'))
# Тест не требует устройства, целевой .so или pyserial.
with patch.dict(sys.modules, {name: Mock() for name in
                             ('chelper', 'serial', 'msgproto')}):
    import reactor
    import serialhdl


class Clock:
    def __init__(self):
        self.now = 1.

    def monotonic(self):
        return self.now

    def poll(self, timeout):
        self.now += max(0., timeout / 1000.)
        return []


class IdentifyTest(unittest.TestCase):
    def run_connect(self, first_mode):
        clock = Clock()
        ffi = Mock()
        lib = Mock()
        ffi.gc.side_effect = lambda value, release: value
        lib.get_monotonic = clock.monotonic
        reactor.chelper.get_ffi.return_value = (ffi, lib)
        serialhdl.chelper.get_ffi.return_value = (ffi, lib)
        r = reactor.PollReactor()
        r._poll = Mock()
        r._poll.poll = clock.poll
        reader = serialhdl.SerialReader(r)
        # Отдельный поток чтения заменён доставкой ACK в reactor.
        reader._bg_thread = lambda: None
        sessions = []
        calls = []
        events = []
        results = []
        original_identify = reader._get_identify_data

        def identify(eventtime):
            events.append('start')
            try:
                return original_identify(eventtime)
            finally:
                events.append('end')

        reader._get_identify_data = identify

        def alloc(*args):
            queue = object()
            sessions.append(queue)
            return queue

        def send(queue, cmd_queue, cmd, count, minclock, reqclock, nid):
            if queue is None:
                raise TypeError('serialqueue is closed')
            calls.append(queue)
            first = queue is sessions[0]
            if first and first_mode == 'ack':
                return

            def answer(eventtime):
                reader.pending_notifications.pop(nid).complete({})
                if not first or first_mode == 'fast':
                    reader.handlers['identify_response', None](
                        {'offset': 0, 'data': b''})

            delay = 4.8 if first and calls.count(queue) == 1 and (
                first_mode in ('retry', 'retry_gap')) else 0.
            r.register_callback(answer, r.monotonic() + delay)

        lib.serialqueue_alloc.side_effect = alloc
        lib.serialqueue_send.side_effect = send
        parser = Mock()
        parser.create_command.return_value = b'query'
        parser.get_constant_float.return_value = None
        parser.get_constant_int.return_value = None
        serialhdl.msgproto.MessageParser.return_value = parser
        reader.msgparser = parser

        def connect(eventtime):
            results.append(reader._start_session(Mock()))
            if first_mode != 'fast':
                if first_mode == 'retry_gap':
                    r.pause(r.monotonic() + 0.3)
                # Нельзя открывать новую очередь до завершения identify.
                self.assertEqual(events, ['start', 'end'])
                self.assertTrue(reader.can_wait_acks)
                self.assertFalse(reader.pending_notifications)
                results.append(reader._start_session(Mock()))
            reader.disconnect()
            r.end()

        def watchdog(eventtime):
            raise AssertionError('identify не завершился')

        r.register_callback(connect)
        r.register_callback(watchdog, r.monotonic() + 15.)
        try:
            r.run()
        finally:
            reader.disconnect()
            r.finalize()
        self.assertEqual(results, [True] if first_mode == 'fast'
                         else [False, True])
        self.assertEqual(events, ['start', 'end'] * len(results))
        self.assertFalse(reader.pending_notifications)
        self.assertNotIn(('identify_response', None), reader.handlers)

    def test_fast_connect(self):
        self.run_connect('fast')

    def test_timeout_during_ack(self):
        self.run_connect('ack')

    def test_timeout_during_retry_pause(self):
        self.run_connect('retry')

    def test_closed_queue_during_retry(self):
        self.run_connect('retry_gap')

    def test_ack_on_closed_queue(self):
        ffi, lib = Mock(), Mock()
        serialhdl.chelper.get_ffi.return_value = (ffi, lib)
        lib.serialqueue_send.side_effect = TypeError('serialqueue is closed')
        reader = serialhdl.SerialReader(Mock())
        reader.serialqueue = None
        with self.assertRaises(serialhdl.error):
            reader.raw_send_wait_ack(b'query', 0, 0, None)
        lib.serialqueue_send.assert_not_called()
        self.assertFalse(reader.pending_notifications)


if __name__ == '__main__':
    logging.disable(logging.CRITICAL)
    unittest.main()
