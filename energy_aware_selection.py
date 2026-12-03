"""Select clients that can afford a training round and retain a reserve."""

import math
from typing import List, Mapping, Optional

from energy_config import (
    CLIENT_CONFIG,
    ENERGY_UNIT,
    MAX_CLIENTS_PER_ROUND,
    MINIMUM_ENERGY_THRESHOLD,
)
from energy_simulator import (
    ClientConfigs,
    EnergyState,
    charge_clients,
    create_energy_state,
    get_round_cost,
)


def select_clients(
    energy_state: Mapping[str, float],
    minimum_energy_threshold: float = MINIMUM_ENERGY_THRESHOLD,
    max_clients: Optional[int] = MAX_CLIENTS_PER_ROUND,
    client_configs: ClientConfigs = CLIENT_CONFIG,
    additional_costs: Optional[Mapping[str, float]] = None,
    round_number: int = 1,
) -> List[str]:
    """Return eligible clients in a rotating per-round priority order.

    A client must cover its estimated round cost and retain the configured
    threshold. Eligibility is recalculated at the start of every round, then
    the configured client order rotates by the per-round participation limit.
    """
    if minimum_energy_threshold < 0:
        raise ValueError("Minimum energy threshold cannot be negative.")
    if max_clients is not None and max_clients < 0:
        raise ValueError("Maximum clients per round cannot be negative.")
    if (
        isinstance(round_number, bool)
        or not isinstance(round_number, int)
        or round_number < 1
    ):
        raise ValueError("Round number must be a positive integer.")
    if additional_costs is None:
        additional_costs = {}
    unknown_cost_clients = set(additional_costs) - set(client_configs)
    if unknown_cost_clients:
        raise ValueError(
            "Additional costs contain unknown clients: "
            + ", ".join(sorted(unknown_cost_clients))
        )
    if any(
        not math.isfinite(cost) or cost < 0
        for cost in additional_costs.values()
    ):
        raise ValueError("Additional energy costs must be finite and non-negative.")

    missing_clients = set(client_configs) - set(energy_state)
    if missing_clients:
        raise ValueError(
            "Energy state is missing clients: "
            + ", ".join(sorted(missing_clients))
        )

    eligible_set = {
        client_id
        for client_id in client_configs
        if energy_state[client_id] > minimum_energy_threshold
        and energy_state[client_id]
        >= (
            get_round_cost(client_id, client_configs)
            + additional_costs.get(client_id, 0.0)
        )
    }

    client_order = list(client_configs)
    if max_clients is not None and client_order:
        rotation = ((round_number - 1) * max_clients) % len(client_order)
        client_order = client_order[rotation:] + client_order[:rotation]
    eligible = [client_id for client_id in client_order if client_id in eligible_set]

    if max_clients is not None:
        eligible = eligible[:max_clients]

    return eligible


def main() -> None:
    """Demonstrate selection and energy updates over five rounds."""
    energy_state = create_energy_state()

    for round_number in range(1, 6):
        selected_clients = select_clients(
            energy_state,
            round_number=round_number,
        )
        print(f"\nRound {round_number}")
        print("Selected clients:", selected_clients)

        if not selected_clients:
            print("No eligible clients remain.")
            break

        energy_used = charge_clients(selected_clients, energy_state)
        print(f"Energy used: {sum(energy_used.values()):.2f} {ENERGY_UNIT}")
        print("Remaining energy:")
        for client_id, remaining in energy_state.items():
            print(f"  {client_id}: {remaining:.2f} {ENERGY_UNIT}")


if __name__ == "__main__":
    main()
