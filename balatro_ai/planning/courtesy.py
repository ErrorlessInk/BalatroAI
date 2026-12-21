"""Staying out of the laptop training's way (author, 12-02: training comes first).

A search run on the laptop follows three rules, checked before it starts
(``scripts/wait_for_memory.py``) and every few seconds while it runs (``must_leave``):

1. it runs only while a deck trainer is running (a python process whose command line holds
   ``balatro_ai.train`` and ``gold\\deck-`` or ``gold/deck-``): between two decks the queue needs
   about 20 GB of free commit memory to start the next trainer, and a search run would hold it up;
2. it leaves when the deck queue's log (``SEARCH_QUEUE_LOG``, the main folder's
   ``runs/takeover/deck-specialists.log``) ends with "not enough free memory, waiting";
3. it leaves when free commit memory falls under ``SEARCH_YIELD_GB`` (1.2 GB; the training's own
   memory guard acts at 0.5 GB).

With ``SEARCH_QUEUE_LOG`` unset only rule 3 applies (tests, other machines).
"""
from __future__ import annotations

import ctypes
import os
import time

WAITING = 'not enough free memory, waiting'
YIELD_BELOW_GB = float(os.environ.get('SEARCH_YIELD_GB', 1.2))
QUEUE_LOG = os.environ.get('SEARCH_QUEUE_LOG', '')
EVERY_SECONDS = 8.
_checked = [0.]


class MemoryYield(SystemExit):
    """This process ends so that the training keeps its memory."""


def below_normal():
    """Run this process at BelowNormal priority."""
    if os.name == 'nt':
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def free_commit_gb():
    """Free commit memory in GB (Windows), or None."""
    if os.name != 'nt':
        return None

    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total_phys', 'avail_phys', 'total_page', 'avail_page',
                                                    'total_virtual', 'avail_virtual', 'avail_extended')]
    status = Status()
    status.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.avail_page / 2 ** 30


def last_line(path):
    """The last non-empty line of a text file ('' if it cannot be read)."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 600))
            lines = f.read().decode('utf-8', 'replace').strip().splitlines()
        return lines[-1] if lines else ''
    except OSError:
        return ''


def queue_is_waiting(path=None):
    return WAITING in last_line(path or QUEUE_LOG)


def is_deck_trainer(command_line):
    return 'balatro_ai.train' in command_line and ('gold\\deck-' in command_line or 'gold/deck-' in command_line)


def deck_trainer_running():
    import psutil

    for process in psutil.process_iter(['name', 'cmdline']):
        try:
            if 'python' in (process.info['name'] or '').lower() and is_deck_trainer(' '.join(process.info['cmdline'] or [])):
                return True
        except psutil.Error:
            continue
    return False


def reason_to_leave():
    """Why a run must not go on, or None. The process list is read at most every few seconds."""
    free = free_commit_gb()
    if free is not None and free < YIELD_BELOW_GB:
        return f'only {free:.1f} GB of commit memory free'
    if QUEUE_LOG and time.monotonic() - _checked[0] > EVERY_SECONDS:
        _checked[0] = time.monotonic()
        if queue_is_waiting():
            return 'the deck queue is waiting for memory'
        if not deck_trainer_running():
            return 'no deck trainer is running'
    return None


def must_leave():
    reason = reason_to_leave()
    if reason:
        raise MemoryYield(f'{reason}: leaving so that training keeps the machine')
