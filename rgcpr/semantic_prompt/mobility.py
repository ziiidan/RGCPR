from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from .config import SemanticPromptConfig


Contact = tuple[int, int]


@dataclass(frozen=True)
class ContactTrace:
    contacts: tuple[tuple[Contact, ...], ...]
    trace_hash: str


def generate_contact_trace(config: SemanticPromptConfig) -> ContactTrace:
    rng = np.random.default_rng(config.seed + 81013)
    pairs = [
        (left, right)
        for left in range(config.num_agents)
        for right in range(left + 1, config.num_agents)
    ]
    rounds: list[tuple[Contact, ...]] = []
    for round_id in range(config.rounds):
        if config.mobility_kind == "chain":
            edges = [(index, index + 1) for index in range(config.num_agents - 1)]
            start = (round_id * config.contacts_per_round) % len(edges)
            selected = tuple(
                edges[(start + offset) % len(edges)]
                for offset in range(min(config.contacts_per_round, len(edges)))
            )
        elif config.mobility_kind == "ring":
            edges = [
                (min(index, (index + 1) % config.num_agents), max(index, (index + 1) % config.num_agents))
                for index in range(config.num_agents)
            ]
            edges = sorted(set(edges))
            start = (round_id * config.contacts_per_round) % len(edges)
            selected = tuple(
                edges[(start + offset) % len(edges)]
                for offset in range(min(config.contacts_per_round, len(edges)))
            )
        elif config.mobility_kind == "all_to_all":
            selected = tuple(pairs)
        else:
            choices = [
                pair
                for pair in pairs
                if rng.random() < config.random_contact_probability
            ]
            if not choices:
                choices = [pairs[int(rng.integers(0, len(pairs)))]]
            order = rng.permutation(len(choices))
            selected = tuple(
                choices[int(index)]
                for index in order[: config.contacts_per_round]
            )
        if config.stress_scenario != "none":
            sources = set(config.stress_source_agents)
            receivers = set(config.stress_receiver_agents)
            if (
                config.stress_scenario == "stale_burst"
                and
                config.stress_isolation_start_round
                <= round_id
                <= config.stress_isolation_end_round
            ):
                selected = tuple(
                    pair
                    for pair in selected
                    if not (
                        (pair[0] in sources and pair[1] not in sources)
                        or (pair[1] in sources and pair[0] not in sources)
                    )
                )
            if round_id == config.stress_shock_round:
                forced = {
                    (min(source, receiver), max(source, receiver))
                    for source in config.stress_source_agents
                    for receiver in config.stress_receiver_agents
                }
                selected = tuple(sorted(forced))
        rounds.append(selected)
    descriptor = {
        "seed": config.seed,
        "kind": config.mobility_kind,
        "num_agents": config.num_agents,
        "rounds": [[[left, right] for left, right in row] for row in rounds],
    }
    if config.stress_scenario != "none":
        descriptor.update(
            {
                "stress_scenario": config.stress_scenario,
                "stress_source_agents": list(config.stress_source_agents),
                "stress_receiver_agents": list(config.stress_receiver_agents),
                "stress_isolation_window": [
                    config.stress_isolation_start_round,
                    config.stress_isolation_end_round,
                ],
                "stress_shock_round": config.stress_shock_round,
            }
        )
    canonical = json.dumps(descriptor, sort_keys=True, separators=(",", ":"))
    return ContactTrace(
        contacts=tuple(rounds),
        trace_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )
