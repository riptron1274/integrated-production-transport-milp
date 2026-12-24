# Integrated production, transport and reusable-rack scheduling

**Operations research | Python | Mixed-integer linear programming (MILP) | SciPy/HiGHS**

## The industrial decision

Can a factory meet its installation commitments with its current fleet of reusable transport racks, or is more rack capacity needed? A production schedule that looks efficient in isolation may still miss delivery commitments if racks are unavailable for the next shipment.

This standalone research prototype jointly schedules production, shipment, rack circulation and installation. It is an illustrative decision-support model, not an industrial deployment.

## Key result: one additional rack removes the delivery bottleneck

In the reproducible **six-panel synthetic example**, the model compares the maximum number of available racks, keeping the production line, two trucks and all timing assumptions unchanged.

| Rack limit | Racks selected | Total installation lateness | Total site waiting | Production makespan |
|---:|---:|---:|---:|---:|
| 1 | 1 | 27 | 6 | 15 |
| 2 | 2 | 0 | 6 | 15 |
| 3 | 2 | 0 | 6 | 15 |
| 4 | 2 | 0 | 6 | 15 |

All durations are in **abstract time units**; lateness and site waiting are summed over panels. The second rack eliminates 27 units of total installation lateness without increasing production speed or reducing production makespan. Allowing three or four racks does not improve the weighted objective in this instance. This illustrates how an optimizer can distinguish a circulating-resource bottleneck from a production-capacity bottleneck. It does not quantify realized cost savings or ROI.

![Example integrated schedule](model1_outputs/model1_schedule.png)

## Model

The MILP selects production start times, dispatch times, rack assignments and installation times. It minimizes a weighted sum of installation lateness, site waiting, activated racks and production makespan. The example uses weights 100, 1, 5 and 0.1 respectively; these are illustrative priorities, not financial costs.

Constraints include:

- Single production line; every panel is produced and shipped once.
- Dispatch after production completion.
- A rack and one truck are occupied for the complete outbound, unload and return trip. A rack cannot serve two simultaneous trips.
- Installation no earlier than arrival or the target time; fixed installation sequence with a minimum gap.

The model assumes deterministic durations, identical racks/trucks, one panel per delivery and discrete production/dispatch times. It abstracts the installation process as a sequence of events. It does not model breakdowns, variable traffic, multiple production lines, stochastic demand or actual capital costs. These would need factory data and validation before operational use.

## Reproduce the result

Use Python 3.10+ and install dependencies:

```bash
python -m pip install -r requirements.txt
python production-transport-rack-model1.py
python -m unittest discover -s tests -v
```

The example is embedded in `create_example_instance()` and requires no proprietary data or commercial solver license. The script runs SciPy's MILP interface to HiGHS and writes the schedule, summary, chart and rack sensitivity CSVs to `model1_outputs/`. To keep prior results unchanged, use a fresh output directory:

```bash
python production-transport-rack-model1.py --output-dir run_example --time-limit 30
```

The 30-second limit applies per solve. Results distinguish an optimal termination (solver tolerance), a validated feasible incumbent when the limit is reached, proven infeasibility and unknown feasibility without a validated incumbent. Check the MIP gap before comparing time-limited results. Equivalent optimal schedules may differ between solver versions. Tests independently verify timing, single-line capacity, rack non-overlap, truck capacity, installation order and the example's bottleneck comparison; they also check solver-status handling.

## Applying it in practice

Replace the illustrative inputs with actual production times, trip times, rack availability and installation targets. Compare feasible alternatives using service, cost and uncertainty scenarios, then review the recommended resource level with production and logistics teams before making a purchase or scheduling decision.
