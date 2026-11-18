"""Compose the request poll from the existing local TP ring and Gloo transport."""
def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def receiver(text):
    text = once(text, "from dataclasses import dataclass", "from dataclasses import dataclass\nfrom functools import partial")
    anchor = """            if recv_reqs is not None:
                recv_reqs = [*recv_reqs, *local_reqs]
            if get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
"""
    text = once(text, anchor, anchor + """                size_exchange = None
                queue = tp_group.mq_broadcaster
                if (
                    queue is not None
                    and queue.supports_size_exchange
                    and tp_group.gloo_timeout is not None
                    and get_exec().moe.elastic_ep_backend is None
                ):
                    # The local ring carries the byte count. Nonempty payloads
                    # still use the group's reliable object transport.
                    size_exchange = partial(
                        queue.broadcast_size, timeout=tp_group.gloo_timeout
                    )
""")
    return once(text, "                    src=tp_group.ranks[0],\n                )\n        return recv_reqs",
                "                    src=tp_group.ranks[0],\n                    size_exchange=size_exchange,\n                )\n        return recv_reqs")


def common(text):
    start = text.index("def broadcast_pyobj(")
    stop = text.index("def point_to_point_pyobj", start)
    block = text[start:stop]
    block = once(block, "torch.cuda.is_available() and not force_cpu_device", "not force_cpu_device and torch.cuda.is_available()")
    block = once(block, "is_musa() and not force_cpu_device", "not force_cpu_device and is_musa()")
    block = once(block, "    force_cpu_device: bool = True,",
                 "    force_cpu_device: bool = True,\n    size_exchange: Optional[Callable[[int], int]] = None,")
    block = once(block, "    if rank == src:", """    def exchange_size(size: int) -> int:
        if size_exchange is not None:
            return size_exchange(size)
        tensor_size = torch.tensor([size], dtype=torch.long, device=device)
        dist.broadcast(tensor_size, src=src, group=dist_group)
        return size if rank == src else tensor_size.item()

    if rank == src:""")
    block = once(block, """            tensor_size = torch.tensor([0], dtype=torch.long, device=device)
            dist.broadcast(tensor_size, src=src, group=dist_group)""", "            exchange_size(0)")
    block = once(block, """            tensor_size = torch.tensor([size], dtype=torch.long, device=device)

            dist.broadcast(tensor_size, src=src, group=dist_group)""", "            exchange_size(size)")
    block = once(block, """        tensor_size = torch.tensor([0], dtype=torch.long, device=device)
        dist.broadcast(tensor_size, src=src, group=dist_group)
        size = tensor_size.item()""", "        size = exchange_size(0)")
    return text[:start] + block + text[stop:]


def coordinator(text):
    anchor = "        # Joiner group ranks are local; shift them into global rank space."
    return once(text, anchor, """        self.gloo_timeout = (
            None
            if "mooncake" in torch_distributed_backend
            else gloo_timeout.total_seconds()
        )
""" + anchor)


def queue(text):
    text = once(text, "import pickle\n", "import pickle\nimport platform\nimport struct\n")
    text = once(text, "class MessageQueue:", """class MessageQueue:
    # This ring publishes slots using ordered byte stores. Other host
    # architectures retain the process group's length broadcast.
    _ordered_stores = platform.machine().lower() in ("x86_64", "amd64")

    @property
    def supports_size_exchange(self) -> bool:
        return self._ordered_stores and self.handle.remote_subscribe_port is None
""")
    for op in ("read", "write"):
        text = once(text, f"    def acquire_{op}(self):", f"    def acquire_{op}(self, timeout: Optional[float] = None):")
    marker = "                    # Release the processor to other threads"
    assert text.count(marker) == 2
    text = text.replace(marker, """                    if timeout is not None and time.monotonic() - start_time >= timeout:
                        raise TimeoutError(
                            "Timed out waiting for a shared-memory broadcast slot"
                        )

""" + marker)
    anchor = "    def broadcast_object(self, obj=None):"
    return once(text, anchor, """    def broadcast_size(self, size: int, timeout: float) -> int:
        \"\"\"Broadcast a payload length in an all-local ring slot.\"\"\"
        if self._is_writer:
            with self.acquire_write(timeout) as buf:
                struct.pack_into("=Q", buf, 0, size)
            return size
        with self.acquire_read(timeout) as buf:
            return struct.unpack_from("=Q", buf)[0]

""" + anchor)


EDITS = {
    "python/sglang/srt/utils/common.py": common,
    "python/sglang/srt/distributed/device_communicators/shm_broadcast.py": queue,
    "python/sglang/srt/distributed/parallel_state.py": coordinator,
    "python/sglang/srt/managers/scheduler_components/request_receiver.py": receiver,
}
