"""Cancellation-safe handoff of a managed subprocess acquired off the owner loop."""
import asyncio
import threading


async def acquire_process(spawn, *args, systemd_unit=None, **kwargs):
    from gateway.session_managed_worker import ManagedWorker
    lock = threading.Lock()
    state = {'cancelled': False, 'process': None}

    def create():
        process = spawn(*args, **kwargs)
        with lock:
            cancelled = state['cancelled']
            if not cancelled:
                state['process'] = process
        if cancelled:
            (ManagedWorker(process, systemd_unit=systemd_unit) if systemd_unit else ManagedWorker(process)).close()
        return process

    pending = asyncio.create_task(asyncio.to_thread(create))
    try:
        process = await asyncio.shield(pending)
        with lock:
            state['process'] = None
        return process
    except asyncio.CancelledError:
        with lock:
            state['cancelled'] = True
            process = state['process']
            state['process'] = None
        if process is not None:
            worker = ManagedWorker(process, systemd_unit=systemd_unit) if systemd_unit else ManagedWorker(process)
            # Shield the executor cleanup future so a second cancellation before cleanup starts
            # cannot cancel worker.close() and leak the spawned process or transient systemd scope.
            cleanup = asyncio.get_running_loop().run_in_executor(None, worker.close)
            cleanup.add_done_callback(lambda fut: fut.exception() if not fut.cancelled() else None)
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                pass
        # If creation still runs, its thread owns cleanup; consume an eventual spawn exception.
        pending.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)
        raise
