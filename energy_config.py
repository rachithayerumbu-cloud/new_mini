"""Shared configuration for the five-client energy simulation."""

from typing import Dict


# Energy values are percentages of each client's configured battery capacity.
ENERGY_UNIT = "%"
MINIMUM_ENERGY_THRESHOLD = 20.0
MAX_CLIENTS_PER_ROUND = 5

# Costs are percentage points per operation. All clients start at 100% energy.
# Costs vary per client so energy drains at different rates, causing different
# clients to reach the 20% threshold at different times during a dynamic
# simulation. No client is hardcoded as low-energy.
CLIENT_CONFIG: Dict[str, Dict[str, float]] = {
    "client1": {
        "initial_energy": 100.0,
        "initial_remaining_energy": 100.0,
        "training_cost": 8.0,
        "communication_cost": 2.0,
    },
    "client2": {
        "initial_energy": 100.0,
        "initial_remaining_energy": 100.0,
        "training_cost": 7.0,
        "communication_cost": 2.0,
    },
    "client3": {
        "initial_energy": 100.0,
        "initial_remaining_energy": 100.0,
        "training_cost": 6.0,
        "communication_cost": 1.5,
    },
    "client4": {
        "initial_energy": 100.0,
        "initial_remaining_energy": 100.0,
        "training_cost": 5.0,
        "communication_cost": 1.0,
    },
    "client5": {
        "initial_energy": 100.0,
        "initial_remaining_energy": 100.0,
        "training_cost": 18.0,
        "communication_cost": 2.0,
    },
}
