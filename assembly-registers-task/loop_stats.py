import argparse
import random
import time
from typing import Dict, Any

from src.datagen import DataGenerator, AssemblySimulator

def analyze_configuration(
    config: Dict[str, Any],
    num_trials: int,
    max_sim_steps: int
) -> Dict[str, float]:
    generator = DataGenerator(
        num_registers=config["num_registers"],
        modulus=config["modulus"],
        max_program_len=config["max_program_len"],
        max_loops=config["max_loops"],
        loop_dist_p=config["loop_dist_p"],
        termination_bias=config["termination_bias"],
        enable_add_sub=True, enable_cp=True, enable_load=True, enable_loops=True,
        seed=int(time.time())
    )
    sim_rng = random.Random()

    programs_with_loop_syntax = 0
    programs_with_non_empty_loops = 0
    halting_non_empty_loop_programs = 0

    for i in range(num_trials):
        generator.rng = random.Random(i)
        program = generator._generate_program(max_depth=config["max_loops"])

        has_loop_syntax = any(inst[0] == 'LOOP_START' for inst in program)
        if not has_loop_syntax:
            continue
        
        programs_with_loop_syntax += 1

        simulator = AssemblySimulator(
            num_registers=config["num_registers"],
            modulus=config["modulus"]
        )
        simulator.load_program(program)
        initial_state = [sim_rng.randint(0, config["modulus"] - 1) for _ in range(config["num_registers"])]
        simulator.set_initial_state(initial_state)

        any_loop_was_entered = False
        
        for _ in range(max_sim_steps):
            if simulator.halted or simulator.pc >= len(simulator.program):
                break

            instruction = simulator.program[simulator.pc]
            if instruction[0] == "LOOP_START":
                r_idx = instruction[1]
                if simulator.registers[r_idx] != 0:
                    any_loop_was_entered = True
            
            if not simulator.step():
                break

        if any_loop_was_entered:
            programs_with_non_empty_loops += 1
            if simulator.halted:
                halting_non_empty_loop_programs += 1

    percent_with_loop_syntax = (programs_with_loop_syntax / num_trials) * 100 if num_trials > 0 else 0
    percent_loops_non_empty = (programs_with_non_empty_loops / programs_with_loop_syntax) * 100 if programs_with_loop_syntax > 0 else 0
    percent_of_non_empty_halting = (halting_non_empty_loop_programs / programs_with_non_empty_loops) * 100 if programs_with_non_empty_loops > 0 else 0
    return {
        "percent_with_loop_syntax": percent_with_loop_syntax,
        "percent_loops_non_empty": percent_loops_non_empty,
        "percent_of_non_empty_halting": percent_of_non_empty_halting,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze halting properties of generated assembly programs with non-empty loops.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--num-trials", type=int, default=1000, help="Number of programs to generate per configuration.")
    parser.add_argument("--max-sim-steps", type=int, default=1000, help="Maximum simulation steps before marking as non-halting.")
    args = parser.parse_args()

    analysis_configs = [
        {"name": "Short, Low Bias", "max_program_len": 15, "max_loops": 3, "loop_dist_p": 0.5, "termination_bias": 0.2},
        {"name": "Short, Mid Bias", "max_program_len": 15, "max_loops": 3, "loop_dist_p": 0.5, "termination_bias": 0.5},
        {"name": "Short, High Bias", "max_program_len": 15, "max_loops": 3, "loop_dist_p": 0.5, "termination_bias": 0.8},
        {"name": "Long, Mid Bias", "max_program_len": 30, "max_loops": 3, "loop_dist_p": 0.7, "termination_bias": 0.5},
        {"name": "Long, High Bias", "max_program_len": 30, "max_loops": 3, "loop_dist_p": 0.7, "termination_bias": 0.8},
        {"name": "Long, More Loops, Mid Bias", "max_program_len": 30, "max_loops": 6, "loop_dist_p": 0.7, "termination_bias": 0.5},
        {"name": "Long, More Loops, High Bias", "max_program_len": 30, "max_loops": 6, "loop_dist_p": 0.7, "termination_bias": 0.8},
        {"name": "Dense Loops, High Bias", "max_program_len": 20, "max_loops": 10, "loop_dist_p": 0.9, "termination_bias": 0.9},
    ]
    common_params = {"num_registers": 4, "modulus": 16}

    print(f"--- Starting Halting Analysis (Non-Empty Loop Aware) ---")
    print(f"Programs per config: {args.num_trials} | Max simulation steps: {args.max_sim_steps}\n")

    header = (
        f"{'Configuration Name':<30} | "
        f"{'P_Syntax (%)':>12} | "
        f"{'P_NonEmpty (%)':>14} | "
        f"{'P_HaltNE (%)':>12}"
    )
    print(header)
    print("-" * len(header))

    for config in analysis_configs:
        full_config = {**common_params, **config}
        results = analyze_configuration(full_config, args.num_trials, args.max_sim_steps)

        row = (
            f"{config['name']:<30} | "
            f"{results['percent_with_loop_syntax']:>11.2f} | "
            f"{results['percent_loops_non_empty']:>13.2f} | "
            f"{results['percent_of_non_empty_halting']:>11.2f}"
        )
        print(row)

    print("\n--- Analysis Complete ---")
    print("P_Syntax (%):   % of generated programs that contained loop syntax.")
    print("P_NonEmpty (%): Of those with syntax, % that had at least one loop execute its body.")
    print("P_HaltNE (%):   Of those with a non-empty loop, % that halted within the step limit.")

if __name__ == "__main__":
    main()

