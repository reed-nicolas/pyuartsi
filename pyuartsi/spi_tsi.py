import struct
import time
from ctypes import *
from .tsi import TSI, Command

from pyftdi.ftdi import Ftdi
from pyftdi.spi import *

# Frames carry at most this much data, which the FPGA buffers whole (SPIToSerial maxBytes)
MAX_BYTES = 4096


class SPITSI(TSI):
    chunk_size = MAX_BYTES

    def list_devices():
        Ftdi.show_devices()

    def __init__(self, url: str = 'ftdi:///1', freq: int = 10E6, cflush_addr: int | str = 0x02010200) -> None:
        """
        Initialize the SPITSI object.
        
        Args:
            url (str): Serial port to connect to
            freq (int): SPI Frequency to use
        """
        spi = SpiController()
        spi.configure(url)
        self.spi = spi.get_port(cs=0, freq=freq, mode=0)
        
        super().__init__(cflush_addr)
    
    def _create_header(self, command: Command, addr: int, size: int = 0) -> bytes:
        """
        Write a header to the SPI TSI.
        
        Args:
            command (Command): Command to send
            addr (int): Address to read/write
            size (int): Number of bytes to read/write
        """
        # conver size to TSI size (number of words - 1)
        tsi_size = max(self.align_word(size) // 4 - 1, 0)
        
        return struct.pack("<I", command) + struct.pack("<Q", addr) + struct.pack("<Q", tsi_size)
    
    def _clock(self, n: int, stop: bool) -> bytes:
        data = self.spi.read(n, start=False, stop=stop)
        if len(data) != n:
            raise IOError(f'short SPI read, {len(data)} of {n} bytes')
        return data

    def _transact(self, frame: bytes, size: int, timeout: float = 1.0) -> bytes:
        """
        Send one frame and return its reply, holding CS low throughout. The FPGA
        answers every frame with 0x88 once it has the whole frame and reply.

        Args:
            frame (bytes): Header and any write data
            size (int): Number of reply bytes, 0 for writes
            timeout (float): Seconds to wait for 0x88

        Any failure leaves the FPGA mid-frame, so the error says to reflash it.
        """
        done = False
        try:
            buffer = self.spi.exchange(frame, readlen=64, start=True, stop=False)
            if len(buffer) != 64:
                raise IOError(f'short SPI read, {len(buffer)} of 64 bytes')
            deadline = time.monotonic() + timeout
            while 0x88 not in buffer:
                if time.monotonic() > deadline:
                    raise TimeoutError('no SPI TSI reply')
                buffer += self._clock(64, False)
            data_start_idx = buffer.index(0x88) + 1
            # The last read raises CS, so it clocks at least one byte
            buffer += self._clock(max(data_start_idx + size - len(buffer), 1), True)
            done = True
            return bytes(buffer[data_start_idx:data_start_idx+size])
        except Exception as e:
            raise IOError(f'{e}, reflash the FPGA') from e
        finally:
            if not done:
                try:
                    self.spi.read(1, start=False, stop=True)
                except Exception:
                    pass  # keep the original error; the FPGA needs a reflash anyway

    def _read_bytes(self, addr: int, size: int) -> bytes:
        data = b''
        for off in range(0, size, MAX_BYTES):
            n = min(MAX_BYTES, size - off)
            cmd = self._create_header(Command.read, addr + off, n)
            data += self._transact(cmd, self.align_word(n))[:n]
        return data

    def _write_bytes(self, addr: int, data: bytes) -> None:
        for off in range(0, len(data), MAX_BYTES):
            chunk = data[off:off+MAX_BYTES]
            n_padding = self.align_word(len(chunk)) - len(chunk)
            cmd = self._create_header(Command.write, addr + off, len(chunk))
            self._transact(cmd + chunk + b'\xFF' * n_padding, 0)
