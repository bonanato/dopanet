from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class RemoteTarget:
    worker_id: str
    neuron_ids: tuple[str, ...]


@dataclass(slots=True)
class RoutingTable:
    targets_by_source: dict[str, tuple[RemoteTarget, ...]] = field(default_factory=dict)

    def get_targets(self, source_id: str) -> tuple[RemoteTarget, ...]:
        return self.targets_by_source.get(source_id, ())

    def add_fanout(
        self,
        source_ids: tuple[str, ...] | list[str],
        target: RemoteTarget,
    ) -> None:
        for source_id in source_ids:
            self.targets_by_source[source_id] = (
                self.targets_by_source.get(source_id, ()) + (target,)
            )
