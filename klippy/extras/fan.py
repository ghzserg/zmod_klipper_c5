# Printer cooling fan
#
# Copyright (C) 2016-2020  Kevin O'Connor <kevin@koconnor.net>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
from collections import deque
from . import pulse_counter, output_pin

FAN_MIN_TIME = 0.100

class Fan:
    def __init__(self, config, default_shutdown_speed=0.):
        self.printer = config.get_printer()
        self.last_fan_value = 0.
        self.last_command_value = 0.
        self.last_fan_time = 0.
        self.command_queue = deque()
        self.command_toolhead = None
        self.command_generation = 0
        # Read config
        self.max_power = config.getfloat('max_power', 1., above=0., maxval=1.)
        self.kick_start_time = config.getfloat('kick_start_time', 0.1,
                                               minval=0.)
        self.off_below = config.getfloat('off_below', default=0.,
                                         minval=0., maxval=1.)
        cycle_time = config.getfloat('cycle_time', 0.010, above=0.)
        hardware_pwm = config.getboolean('hardware_pwm', False)
        shutdown_speed = config.getfloat(
            'shutdown_speed', default_shutdown_speed, minval=0., maxval=1.)
        # Setup pwm object
        ppins = self.printer.lookup_object('pins')
        self.mcu_fan = ppins.setup_pin('pwm', config.get('pin'))
        self.mcu_fan.setup_max_duration(0.)
        self.mcu_fan.setup_cycle_time(cycle_time, hardware_pwm)
        shutdown_power = max(0., min(self.max_power, shutdown_speed))
        self.mcu_fan.setup_start_value(0., shutdown_power)

        self.enable_pin = None
        enable_pin = config.get('enable_pin', None)
        if enable_pin is not None:
            self.enable_pin = ppins.setup_pin('digital_out', enable_pin)
            self.enable_pin.setup_max_duration(0.)

        # Setup tachometer
        self.tachometer = FanTachometer(config)

        # Register callbacks
        self.printer.register_event_handler("gcode:request_restart",
                                            self._handle_request_restart)

    def get_mcu(self):
        return self.mcu_fan.get_mcu()
    def _normalize_speed(self, value):
        if value < self.off_below:
            value = 0.
        return max(0., min(self.max_power, value * self.max_power))
    def set_speed(self, print_time, value):
        value = self._normalize_speed(value)
        if value == self.last_fan_value:
            return
        mcu = self.mcu_fan.get_mcu()
        if not mcu.is_fileoutput():
            eventtime = self.printer.get_reactor().monotonic()
            min_print_time = mcu.estimated_print_time(eventtime) + FAN_MIN_TIME
            print_time = max(print_time, min_print_time)
        print_time = max(self.last_fan_time + FAN_MIN_TIME, print_time)
        if self.enable_pin:
            if value > 0 and self.last_fan_value == 0:
                self.enable_pin.set_digital(print_time, 1)
            elif value == 0 and self.last_fan_value > 0:
                self.enable_pin.set_digital(print_time, 0)
        if (value and value < self.max_power and self.kick_start_time
            and (not self.last_fan_value or value - self.last_fan_value > .5)):
            # Run fan at full speed for specified kick_start_time
            self.mcu_fan.set_pwm(print_time, self.max_power)
            print_time += self.kick_start_time
        self.mcu_fan.set_pwm(print_time, value)
        self.last_fan_time = print_time
        self.last_fan_value = value
    def _queue_speed(self, print_time, value, generation):
        if generation != self.command_generation:
            return
        queue = self.command_queue
        if queue and queue[-1][0] == print_time:
            queue[-1] = (print_time, value)
        else:
            queue.append((print_time, value))
        self.command_toolhead.note_mcu_movequeue_activity(print_time)
    def _flush_speed(self, flush_time):
        # Объединяем запросы до отправки PWM, сохраняя порядок движений.
        queue = self.command_queue
        mcu = self.get_mcu()
        min_time = 0.
        if not mcu.is_fileoutput():
            eventtime = self.printer.get_reactor().monotonic()
            min_time = mcu.estimated_print_time(eventtime) + FAN_MIN_TIME
        while queue:
            next_time = max(queue[0][0], self.last_fan_time + FAN_MIN_TIME,
                            min_time)
            if next_time > flush_time:
                self.command_toolhead.note_mcu_movequeue_activity(next_time)
                return
            while len(queue) > 1 and queue[1][0] <= next_time:
                queue.popleft()
            _, value = queue.popleft()
            self.set_speed(next_time, value)
        self.command_toolhead.note_mcu_movequeue_activity(self.last_fan_time)
    def set_speed_from_command(self, value):
        normalized = self._normalize_speed(value)
        if normalized == self.last_command_value:
            return
        self.last_command_value = normalized
        if self.command_toolhead is None:
            self.command_toolhead = self.printer.lookup_object('toolhead')
            self.command_toolhead.register_flush_callback(self._flush_speed)
        generation = self.command_generation
        self.command_toolhead.register_lookahead_callback(
            lambda pt: self._queue_speed(pt, value, generation))
    def _handle_request_restart(self, print_time):
        self.command_generation += 1
        self.command_queue.clear()
        self.last_command_value = 0.
        self.set_speed(print_time, 0.)

    def get_status(self, eventtime):
        tachometer_status = self.tachometer.get_status(eventtime)
        return {
            'speed': self.last_fan_value,
            'rpm': tachometer_status['rpm'],
        }

class FanTachometer:
    def __init__(self, config):
        printer = config.get_printer()
        self._freq_counter = None

        pin = config.get('tachometer_pin', None)
        if pin is not None:
            self.ppr = config.getint('tachometer_ppr', 2, minval=1)
            poll_time = config.getfloat('tachometer_poll_interval',
                                        0.0015, above=0.)
            sample_time = 1.
            self._freq_counter = pulse_counter.FrequencyCounter(
                printer, pin, sample_time, poll_time)

    def get_status(self, eventtime):
        if self._freq_counter is not None:
            rpm = self._freq_counter.get_frequency() * 30. / self.ppr
        else:
            rpm = None
        return {'rpm': rpm}

class PrinterFan:
    def __init__(self, config):
        self.fan = Fan(config)
        # Register commands
        gcode = config.get_printer().lookup_object('gcode')
        gcode.register_command("M106", self.cmd_M106)
        gcode.register_command("M107", self.cmd_M107)
    def get_status(self, eventtime):
        return self.fan.get_status(eventtime)
    def cmd_M106(self, gcmd):
        # Set fan speed
        value = gcmd.get_float('S', 255., minval=0.) / 255.
        # Ensure the 24V power rail (DC24V_CTL) is switched on so that the
        # fan actually receives power, regardless of the configured 'value'.
        output_pin.force_output_pin_on(self.printer, 'DC24V_CTL')
        self.fan.set_speed_from_command(value)
    def cmd_M107(self, gcmd):
        # Turn fan off
        self.fan.set_speed_from_command(0.)

def load_config(config):
    return PrinterFan(config)
