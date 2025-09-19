############################################################################
# Parallel data generation for the assembly language
############################################################################

import argparse
import math
import random
import multiprocessing
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

class AssemblySimulator:
    """
    Simulates a simple, custom assembly language with registers and modular arithmetic.

    This simulator can load a program, set an initial state for its registers,
    and execute the program step by step. The language includes basic arithmetic
    operations (ADD, SUB), data movement (CP, LOAD), and looping constructs
    (LOOP_START, LOOP_END).

    Attributes:
        num_registers (int): The number of registers available in the simulator.
        modulus (int): The modulus for all arithmetic operations.
        registers (List[int]): The current values stored in the registers.
        pc (int): The program counter, indicating the next instruction to execute.
        program (List[Tuple]): The loaded program, a list of instruction tuples.
        halted (bool): A flag indicating if the program has finished execution.
    """

    def __init__(self, num_registers: int, modulus: int):
        """
        Initializes the AssemblySimulator.

        Args:
            num_registers (int): The number of registers for the simulated machine.
            modulus (int): The modulus to use for arithmetic operations.
        """
        if not num_registers > 0:
            raise ValueError("Number of registers must be positive.")
        if not modulus > 0:
            raise ValueError("Modulus for arithmetic must be positive.")
        self.num_registers = num_registers
        self.modulus = modulus
        self.reset()

    def reset(self):
        """Resets the simulator to its initial state."""
        self.registers = [0] * self.num_registers
        self.pc = 0
        self.program = []
        self.loop_map = {}
        self.halted = False
        self.loop_stack = []

    def load_program(self, program: List[Tuple]):
        """
        Loads a program into the simulator.

        Args:
            program (List[Tuple]): A list of instructions.
        """
        self.program = program
        self.loop_map = self._map_loops(program)

    def set_initial_state(self, initial_values: List[int]):
        """
        Sets the initial values of the registers.

        Args:
            initial_values (List[int]): A list of starting values for the registers.
        """
        if len(initial_values) != self.num_registers:
            raise ValueError(f"Expected {self.num_registers} initial values, but got {len(initial_values)}")
        self.registers = [v % self.modulus for v in initial_values]

    def get_state(self) -> List[int]:
        """Returns a copy of the current register values."""
        return self.registers[:]

    def step(self) -> bool:
        """
        Executes a single instruction and updates the simulator's state.

        Returns:
            bool: True if the program is still running, False if it has halted.
        """
        if self.halted or self.pc >= len(self.program):
            self.halted = True
            return False
        instruction = self.program[self.pc]
        op = instruction[0]
        next_pc = self.pc + 1
        if op == "CP":
            _, r_a, r_b = instruction
            self.registers[r_a] = self.registers[r_b]
        elif op == "LOAD":
            _, r_a, val = instruction
            self.registers[r_a] = val % self.modulus
        elif op == "ADD":
            _, r_a, r_b = instruction
            self.registers[r_a] = (self.registers[r_a] + self.registers[r_b]) % self.modulus
        elif op == "SUB":
            _, r_a, r_b = instruction
            self.registers[r_a] = (self.registers[r_a] - self.registers[r_b] + self.modulus) % self.modulus
        elif op == "LOOP_START":
            _, r_idx = instruction
            if self.registers[r_idx] == 0:
                next_pc = self.loop_map[self.pc] + 1
            else:
                self.loop_stack.append((self.pc, r_idx))
        elif op == "LOOP_END":
            start_pc, r_idx_to_check = self.loop_stack[-1]
            if self.registers[r_idx_to_check] != 0:
                next_pc = start_pc + 1
            else:
                self.loop_stack.pop()
        self.pc = next_pc
        if self.pc >= len(self.program):
            self.halted = True
        return not self.halted

    @staticmethod
    def _map_loops(program: List[Tuple]) -> Dict[int, int]:
        """Pre-calculates the matching LOOP_END for each LOOP_START."""
        mapping = {}
        stack = []
        for i, instruction in enumerate(program):
            op = instruction[0]
            if op == "LOOP_START":
                stack.append(i)
            elif op == "LOOP_END":
                if not stack:
                    raise ValueError("Malformed program: Unmatched LOOP_END.")
                start_index = stack.pop()
                mapping[start_index] = i
        if stack:
            raise ValueError("Malformed program: Unmatched LOOP_START.")
        return mapping

class AssemblyTokenizer:
    """
    Handles the conversion between textual assembly/state and integer token IDs.

    This class builds a vocabulary based on the assembly language's instructions,
    registers, and value range. It can then encode a string representation of
    a program or state into a list of token IDs and decode them back into a string.

    Attributes:
        vocab_size (int): The total number of unique tokens.
        pad_token_id (int): The ID for the padding token.
    """

    def __init__(self, num_registers: int, modulus: int):
        """
        Initializes the AssemblyTokenizer.

        Args:
            num_registers (int): The number of registers to include in the vocabulary.
            modulus (int): The range of literal values (0 to modulus-1) to include.
        """
        self.num_registers = num_registers
        self.modulus = modulus
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: List[str] = []
        self.pad_token_id: Optional[int] = None
        self._build_vocab()

    def _add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            token_id = len(self.id_to_token)
            self.id_to_token.append(token)
            self.token_to_id[token] = token_id
        return self.token_to_id[token]

    def _build_vocab(self):
        """Constructs the vocabulary from all possible tokens."""
        instructions = ["CP", "LOAD", "ADD", "SUB", "LOOP_START", "LOOP_END"]
        for inst in instructions:
            self._add_token(inst)
        for i in range(self.num_registers):
            self._add_token(f"R{i}")
        for i in range(self.modulus):
            self._add_token(f"VAL_{i}")
        structural_tokens = ["[", "]", "{", "}"]
        for token in structural_tokens:
            self._add_token(token)
        self._add_token("HALTED_0")
        self._add_token("HALTED_1")
        self.pad_token_id = self._add_token("<PAD>")

    @property
    def vocab_size(self) -> int:
        """Returns the total number of unique tokens."""
        return len(self.id_to_token)

    def encode(self, text: str) -> List[int]:
        """
        Converts a space-separated string of tokens into a list of token IDs.

        Args:
            text (str): The input string.

        Returns:
            List[int]: The corresponding list of token IDs.
        """
        tokens = text.split(' ')
        return [self.token_to_id[token] for token in tokens if token]

    def decode(self, token_ids: List[int]) -> str:
        """
        Converts a list of token IDs back into a space-separated string.

        Args:
            token_ids (List[int]): The list of token IDs to decode.

        Returns:
            str: The decoded string, with padding tokens removed.
        """
        return " ".join([self.id_to_token[id] for id in token_ids if id != self.pad_token_id])

class DepthLimitedBracketGenerator:
    """
    Generates well-formed bracket sequences with constraints on length and depth.

    This class uses dynamic programming to sample uniformly from the set of all
    valid bracket sequences (Dyck paths) given a specified number of pairs `n`
    and a maximum nesting depth `d`. This is used to create the structural
    skeleton for loops in the `DataGenerator`.
    """

    def __init__(self, max_n: int, max_d: int):
        """
        Initializes the generator and pre-computes the DP table.

        Args:
            max_n (int): The maximum number of bracket pairs to support.
            max_d (int): The maximum nesting depth to support.
            seed (Optional[int]): A seed for the random number generator.
        """
        if max_n < 0 or max_d < 0:
            raise ValueError("Max pairs (n) and max depth (d) must be non-negative.")
        self.max_n = max_n
        self.max_d = max_d
        self.log_dp_table = self._build_log_dp_table(max_n, max_d)

    def _log_sum_exp(self, log_terms: List[float]) -> float:
        if not log_terms:
            return -math.inf
        max_term = max(log_terms)
        if max_term == -math.inf:
            return -math.inf
        sum_of_exp = sum(math.exp(term - max_term) for term in log_terms)
        return max_term + math.log(sum_of_exp)

    def _build_log_dp_table(self, max_n: int, max_d: int) -> List[List[float]]:
        """Builds a DP table for the number of valid bracket sequences."""
        log_dp = [[-math.inf] * (max_d + 1) for _ in range(max_n + 1)]
        for d in range(max_d + 1):
            log_dp[0][d] = 0.0
        for n in range(1, max_n + 1):
            for d in range(1, max_d + 1):
                terms_to_sum = []
                for k in range(n):
                    log_a = log_dp[k][d - 1]
                    log_b = log_dp[n - 1 - k][d]
                    if log_a > -math.inf and log_b > -math.inf:
                        terms_to_sum.append(log_a + log_b)
                log_dp[n][d] = self._log_sum_exp(terms_to_sum)
        return log_dp

    def _generate_recursive(self, n: int, d: int, rng: random.Random) -> str:
        """Recursively constructs a bracket sequence based on the DP table."""
        if n == 0:
            return ""
        log_weights = []
        for k in range(n):
            log_a = self.log_dp_table[k][d - 1]
            log_b = self.log_dp_table[n - 1 - k][d]
            log_weights.append(log_a + log_b if (log_a > -math.inf and log_b > -math.inf) else -math.inf)
        max_log_weight = max(log_weights)
        exp_weights = [math.exp(w - max_log_weight) if w > -math.inf else 0 for w in log_weights]
        chosen_k = rng.choices(range(n), weights=exp_weights, k=1)[0]
        part_a = self._generate_recursive(chosen_k, d - 1, rng)
        part_b = self._generate_recursive(n - 1 - chosen_k, d, rng)
        return f"({part_a}){part_b}"

    def generate(self, n: int, max_d: int, rng: random.Random) -> str:
        """
        Generates a random, well-formed bracket string.

        Args:
            n (int): The number of bracket pairs '()'.
            max_d (int): The maximum allowed nesting depth.

        Returns:
            str: A string of `n` pairs of matching brackets.
        """
        if n > self.max_n or max_d > self.max_d:
            raise ValueError("Requested n or max_d exceeds pre-computed table size.")
        if self.log_dp_table[n][max_d] == -math.inf:
            return ""
        return self._generate_recursive(n, max_d, rng)

class DataGenerator:
    """
    Generates synthetic assembly programs and their execution traces.

    This class orchestrates the creation of training examples. It generates a
    random program, including a random loop structure determined by the
    `DepthLimitedBracketGenerator`, and then uses the `AssemblySimulator`
    to execute it and record the trace of register states.
    """
    def __init__(
        self,
        num_registers: int,
        modulus: int,
        max_program_len: int,
        max_loops: int,
        termination_bias: float = 0.5,
        loop_dist_p: float = 0.3,
        enable_add_sub: bool = False,
        enable_cp: bool = False,
        enable_load: bool = False,
        enable_loops: bool = False
    ):
        """
        Initializes the DataGenerator.

        Args:
            num_registers (int): The number of registers for generated programs.
            modulus (int): The modulus for arithmetic.
            max_program_len (int): The maximum length of a generated program.
            max_loops (int): The maximum number of loops in a program.
            termination_bias (float): Weight to bias instruction generation inside
                loops towards operations that help loops terminate.
            loop_dist_p (float): The `p` parameter for a binomial distribution
                used to sample the number of loops, controlling the density of loops.
            enable_add_sub (bool): Enables the ADD and SUB instructions.
            enable_cp (bool): Enables the CP instruction.
            enable_load (bool): Enables the LOAD instruction.
            enable_loops (bool): Enables the LOOP_START and LOOP_END instructions.
        """
        self.num_registers = num_registers
        self.modulus = modulus
        self.max_program_len = max_program_len
        self.enable_loops = enable_loops
        self.max_loops = min(max_loops, max_program_len // 2) if self.enable_loops and max_loops is not None else 0
        self.instructions = []
        if enable_add_sub:
            self.instructions.extend(["ADD", "SUB"])
        if enable_cp:
            self.instructions.append("CP")
        if enable_load:
            self.instructions.append("LOAD")

        self.bracket_generator = DepthLimitedBracketGenerator(
            max_n=self.max_loops,
            max_d=self.max_loops,
        )
        self.termination_bias_weight = termination_bias
        self.loop_dist_p = loop_dist_p

    def _generate_filler_op(self, rng: random.Random, loop_control_reg: Optional[int] = None) -> Optional[Tuple]:
        """Generates a random non-loop instruction from the enabled set."""
        if loop_control_reg is not None and rng.random() < self.termination_bias_weight:
            biased_ops = []
            if "SUB" in self.instructions:
                biased_ops.append("SUB")
            if "ADD" in self.instructions:
                biased_ops.append("ADD")
            if "CP" in self.instructions:
                biased_ops.append("CP")
            if "LOAD" in self.instructions:
                biased_ops.append("LOAD_ZERO")
            if biased_ops:
                chosen_op = rng.choice(biased_ops)
                if chosen_op == "LOAD_ZERO":
                    return ("LOAD", loop_control_reg, 0)
                r_b = rng.randint(0, self.num_registers - 1)
                if chosen_op == "CP" and self.num_registers > 1:
                    while r_b == loop_control_reg:
                        r_b = rng.randint(0, self.num_registers - 1)
                return (chosen_op, loop_control_reg, r_b)
        if not self.instructions:
            return None
        inst_type = rng.choice(self.instructions)
        r_a = rng.randint(0, self.num_registers - 1)
        if inst_type == "LOAD":
            val = rng.randint(0, self.modulus - 1)
            return (inst_type, r_a, val)
        else:
            r_b = rng.randint(0, self.num_registers - 1)
            return (inst_type, r_a, r_b)

    def _calculate_binomial_weights(self, n: int, p: float) -> List[float]:
        """Calculates binomial distribution weights for sampling the number of loops."""
        if p == 0.0:
            return [1.0] + [0.0] * n
        if p == 1.0:
            return [0.0] * n + [1.0]
        log_probs = []
        for i in range(n + 1):
            log_n_choose_i = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            log_prob = log_n_choose_i + i * math.log(p) + (n - i) * math.log(1 - p)
            log_probs.append(log_prob)
        max_log_prob = max(log_probs)
        weights = [math.exp(lp - max_log_prob) for lp in log_probs]
        return weights

    def _generate_program(self, rng: random.Random, max_depth: int) -> List[Tuple]:
        """Generates a complete random assembly program."""
        prog_len = rng.randint(1, self.max_program_len)
        possible_k = min(self.max_loops, prog_len // 2)
        if possible_k > 0:
            p = self.loop_dist_p
            k_values = list(range(possible_k + 1))
            probabilities = self._calculate_binomial_weights(possible_k, p)
            k = rng.choices(k_values, weights=probabilities, k=1)[0]
        else:
            k = 0
        num_filler_slots = prog_len - (2 * k)
        if num_filler_slots > 0 and not self.instructions:
            return []
        program = [None] * prog_len
        if k == 0:
            for i in range(prog_len):
                program[i] = self._generate_filler_op(rng=rng)
            return [inst for inst in program if inst is not None]
        bracket_str = self.bracket_generator.generate(k, max_depth, rng)
        brackets = list(bracket_str)
        all_indices = list(range(prog_len))
        rng.shuffle(all_indices)
        loop_indices = sorted(all_indices[:len(brackets)])
        loop_control_map = {}
        temp_program_structure = [None] * prog_len
        for i, pos in enumerate(loop_indices):
            temp_program_structure[pos] = brackets[i]
        active_loop_stack = []
        for i, item in enumerate(temp_program_structure):
            if item == '(':
                active_loop_stack.append(i)
            if active_loop_stack:
                loop_start_pos = active_loop_stack[-1]
                loop_control_map[i] = loop_start_pos
            if item == ')':
                active_loop_stack.pop()
        control_reg_at_pos = {}
        for i, pos in enumerate(loop_indices):
            if brackets[i] == "(":
                reg = rng.randint(0, self.num_registers - 1)
                program[pos] = ("LOOP_START", reg)
                control_reg_at_pos[pos] = reg
            else: # ")"
                program[pos] = ("LOOP_END",)
        for i in range(prog_len):
            if program[i] is None:
                control_reg = None
                if i in loop_control_map:
                    loop_start_pos = loop_control_map[i]
                    control_reg = control_reg_at_pos.get(loop_start_pos)
                program[i] = self._generate_filler_op(rng=rng, loop_control_reg=control_reg)
        return [inst for inst in program if inst is not None]

    def generate_trace(
        self,
        rng: random.Random,
        max_steps: int,
        max_depth: int,
        zero_initial_state: bool = False
    ) -> Tuple[List[Tuple], List[int], List[List[int]], bool]:
        """
        Generates a program and simulates it to produce an execution trace.

        Args:
            max_steps (int): The maximum number of simulation steps to run.
            max_depth (int): The maximum nesting depth for loops in the program.
            zero_initial_state (bool): If True, start with all registers at 0.
                If False, generate a random initial state.

        Returns:
            A tuple containing:
            - The generated program (List[Tuple]).
            - The initial register state (List[int]).
            - The trace of register states over time (List[List[int]]).
            - A boolean indicating if the program halted (bool).
        """
        program = self._generate_program(rng, max_depth)
        if zero_initial_state:
            initial_state = [0 for _ in range(self.num_registers)]
        else:
            initial_state = [rng.randint(0, self.modulus - 1) for _ in range(self.num_registers)]
        simulator = AssemblySimulator(self.num_registers, self.modulus)
        simulator.load_program(program)
        simulator.set_initial_state(initial_state)
        trace = [simulator.get_state()]
        is_running = True
        for _ in range(max_steps):
            if not is_running:
                break
            is_running = simulator.step()
            trace.append(simulator.get_state())
        return program, initial_state, trace, simulator.halted

def format_program(program: List[Tuple]) -> str:
    """Formats a program from its internal tuple representation to a string."""
    outer_parts = []
    for inst in program:
        op = inst[0]
        inner_parts = [op]
        if op == "LOAD":
            inner_parts.append(f"R{inst[1]}")
            inner_parts.append(f"VAL_{inst[2]}")
        elif op in ["CP", "ADD", "SUB", "LOOP_START"]:
            for arg in inst[1:]:
                inner_parts.append(f"R{arg}")
        outer_parts.append(f"[ {' '.join(inner_parts)} ]")
    return " ".join(outer_parts)

def format_state(state: List[int], halted: bool) -> str:
    """Formats a register state and halt status into a string."""
    vals = " ".join([f"VAL_{v}" for v in state])
    halt_token = "HALTED_1" if halted else "HALTED_0"
    return f"{{ {vals} {halt_token} }}"

def create_training_example(
    generator: DataGenerator,
    max_steps: int,
    mode: str,
    include_initial_state: bool,
    max_depth: int
) -> str:
    """Creates a single serialized training example string."""
    program, initial_state, trace, halted = generator.generate_trace(max_steps, max_depth, not include_initial_state)
    program_str = format_program(program)
    initial_state_str = format_state(initial_state, halted=False)
    parts = []
    if include_initial_state:
        parts.append(initial_state_str)
    parts.append(program_str)
    if mode == "state_by_state":
        for i in range(1, len(trace)):
            step_halted = halted and (i >= len(trace) - 1)
            parts.append(format_state(trace[i], step_halted))
    elif mode == "direct_to_final":
        final_state = trace[-1]
        parts.append(format_state(final_state, halted))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return " ".join(parts)

class PadCollate:
    """
    A collate function for a DataLoader that pads sequences in a batch.

    This is used to ensure that all sequences in a batch have the same length
    by adding a specified padding token to the shorter sequences. It is a
    callable class, designed to be passed to the `collate_fn` argument
    of a `torch.utils.data.DataLoader`.
    """
    def __init__(self, pad_id: int):
        """
        Initializes the PadCollate object.

        Args:
            pad_id (int): The token ID to use for padding.
        """
        self.pad_id = pad_id

    def __call__(self, batch: List[torch.Tensor]) -> torch.Tensor:
        """
        Pads a batch of sequences.

        Args:
            batch (List[torch.Tensor]): A list of 1D tensors (sequences) of
                                         varying lengths.

        Returns:
            torch.Tensor: A 2D tensor containing the padded sequences.
        """
        max_len = max(len(seq) for seq in batch)
        padded_batch = torch.full((len(batch), max_len), self.pad_id, dtype=torch.long)
        for i, seq in enumerate(batch):
            padded_batch[i, :len(seq)] = seq
        return padded_batch

def init_worker(generator_obj, tokenizer_obj):
    """Initializes a worker process with shared objects."""
    global worker_generator
    global worker_tokenizer
    worker_generator = generator_obj
    worker_tokenizer = tokenizer_obj

def _create_sample_worker(seed: int) -> torch.Tensor:
    """A worker process task that uses pre-initialized global objects."""
    rng = random.Random(seed)

    program, initial_state, trace, halted = worker_generator.generate_trace(
        rng,
        worker_generator.max_exec_steps_placeholder,
        worker_generator.max_nesting_depth_placeholder,
        not worker_generator.include_initial_state_placeholder
    )

    program_str = format_program(program)
    initial_state_str = format_state(initial_state, halted=False)
    parts = []
    if worker_generator.include_initial_state_placeholder:
        parts.append(initial_state_str)
    parts.append(program_str)

    if worker_generator.mode_placeholder == "direct_to_final":
        final_state = trace[-1]
        parts.append(format_state(final_state, halted))
    else:
        for i in range(1, len(trace)):
            step_halted = halted and (i >= len(trace) - 1)
            parts.append(format_state(trace[i], step_halted))

    text_example = " ".join(parts)
    token_ids = worker_tokenizer.encode(text_example)
    return torch.tensor(token_ids, dtype=torch.long)

class AssemblyDataset(Dataset):
    """
    A PyTorch Dataset for generating and serving assembly language examples.

    This class creates a dataset of synthetic assembly programs and their
    execution outcomes. On initialization, it generates a fixed number of
    samples and stores them in memory. It handles the entire pipeline from
    program generation to tokenization.

    Attributes:
        tokenizer (AssemblyTokenizer): The tokenizer used for this dataset.
        vocab_size (int): The vocabulary size from the tokenizer.
    """

    def __init__(
        self,
        num_registers: int,
        modulus: int,
        max_program_len: int = 15,
        max_loops: Optional[int] = None,
        max_nesting_depth: int = 5,
        num_samples: int = 10000,
        max_exec_steps: int = 20,
        mode: str = "direct_to_final",
        include_initial_state: bool = True,
        seed: int = 42,
        termination_bias: float = 0.5,
        loop_dist_p: float = 0.3,
        enable_add_sub: bool = False,
        enable_cp: bool = False,
        enable_load: bool = False,
        enable_loops: bool = False,
    ):
        """
        Initializes the AssemblyDataset.

        Args:
            num_registers (int): The number of registers for the assembly language.
            modulus (int): The modulus for arithmetic operations.
            max_program_len (int): The maximum length for generated programs.
            max_loops (Optional[int]): The maximum number of loops allowed.
            max_nesting_depth (int): The maximum nesting depth for loops.
            num_samples (int): The total number of examples to generate.
            max_exec_steps (int): The maximum steps to simulate program execution.
            mode (str): The format of the output sequence. Can be
                'direct_to_final' (program -> final state) or 'state_by_state'
                (program -> state_1 -> state_2 ...).
            include_initial_state (bool): Whether to prepend the initial state
                to the training example string.
            seed (int): Random seed for reproducibility.
            termination_bias (float): Bias for generating potentially loop-terminating instructions.
            loop_dist_p (float): Parameter for binomial distribution of loop counts.
            enable_add_sub (bool): Enables the ADD and SUB instructions.
            enable_cp (bool): Enables the CP instruction.
            enable_load (bool): Enables the LOAD instruction.
            enable_loops (bool): Enables the LOOP_START and LOOP_END instructions.
        """
        print("Initializing AssemblyDataset.")
        self.tokenizer = AssemblyTokenizer(num_registers, modulus)
        self.generator = DataGenerator(
            num_registers, modulus, max_program_len, max_loops,
            termination_bias, loop_dist_p, enable_add_sub, enable_cp,
            enable_load, enable_loops
        )
        self.max_exec_steps = max_exec_steps
        self.mode = mode
        self.include_initial_state = include_initial_state
        self.max_nesting_depth = max_nesting_depth
        self.generator.max_exec_steps_placeholder = max_exec_steps
        self.generator.max_nesting_depth_placeholder = max_nesting_depth
        self.generator.include_initial_state_placeholder = include_initial_state
        self.generator.mode_placeholder = mode
        print("Generating data in parallel...")
        seeds = [seed + i for i in range(num_samples)]
        initargs = (self.generator, self.tokenizer)
        with multiprocessing.Pool(initializer=init_worker, initargs=initargs, processes=multiprocessing.cpu_count() - 1) as pool:
            self.data = pool.map(_create_sample_worker, seeds)
        # print("\n--- Inspecting a few generated samples ---")
        # num_to_inspect = min(3, num_samples)
        # if num_to_inspect > 0:
        #     for i in range(num_to_inspect):
        #         sample_tensor = self.data[i]
        #         print(f"\n---- Sample {i + 1}:")
        #         print(f"  Encoded Tensor (first 50 tokens): {sample_tensor[:50].tolist()}...")
        #         decoded_text = self.tokenizer.decode(sample_tensor.tolist())
        #         print(f"  Decoded Text: {decoded_text}")
        # print("----------------------------------------\n")
        print(f"Generated {num_samples} samples.")

    def __len__(self) -> int:
        """Returns the number of samples in the dataset."""
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Retrieves the tokenized sample at the given index."""
        return self.data[idx]

    @property
    def vocab_size(self):
        """Returns the vocabulary size of the tokenizer."""
        return self.tokenizer.vocab_size

def main(args):
    """
    Main function to demonstrate and test the data generation pipeline.
    
    This function performs two main functions:
    1.  Simulator Test: It runs a hardcoded assembly program through the
        `AssemblySimulator` to verify its correctness by checking the final
        register values against expected results.
    2.  Dataset Creation and Inspection: It initializes an `AssemblyDataset`,
        which generates a collection of random programs and their execution
        traces. It then wraps the dataset in a PyTorch `DataLoader`,
        extracts one batch, and prints a decoded example to show the final
        data format.
    """
    torch.manual_seed(args.seed)
    if args.run_test:
        print("1. Testing the Simulator\n")
        test_program = [
            ("LOAD", 0, 3),      # PC 0: R0 = 3
            ("LOAD", 1, 10),     # PC 1: R1 = 10
            ("LOAD", 2, 1),      # PC 2: R2 = 1 (to be used for subtraction)
            ("LOOP_START", 0),   # PC 3: Loop while R0 != 0
            ("SUB", 0, 2),       # PC 4: R0 = R0 - R2  (R0--)
            ("ADD", 1, 2),       # PC 5: R1 = R1 + R2  (R1++)
            ("LOOP_END",),       # PC 6: End of loop
        ]
        print(f"Executing Program: {test_program}")
        sim = AssemblySimulator(num_registers=args.num_registers, modulus=args.modulus)
        sim.load_program(test_program)
        print(f"Initial State: {sim.get_state()}")
        for i in range(args.max_exec_steps):
            sim.step()
            print(f"Step {i+1:2d}: PC={sim.pc}, Regs={sim.get_state()}, Halted={sim.halted}")
            if sim.halted:
                break
        print(f"\nFinal Registers: {sim.get_state()}")
        print(f"Expected R0=0, R1=13. Got R0={sim.registers[0]}, R1={sim.registers[1]}")
        assert sim.registers[0] == 0, "Final R0 value is incorrect!"
        assert sim.registers[1] == 13, "Final R1 value is incorrect!"
        print("Simulator test passed.")
        print("-" * 20)

    print("\n\n2. Creating a Dataset and DataLoader\n")
    dataset = AssemblyDataset(
        num_registers=args.num_registers,
        modulus=args.modulus,
        max_program_len=args.max_program_len,
        max_loops=args.max_program_len // 2,
        max_nesting_depth=min(args.max_nesting_depth, args.max_program_len // 2),
        num_samples=args.num_samples,
        max_exec_steps=args.max_exec_steps,
        mode=args.mode,
        include_initial_state=args.include_initial_state,
        seed=args.seed,
        termination_bias=args.termination_bias,
        loop_dist_p=args.loop_dist_p,
        enable_add_sub=args.enable_add_sub,
        enable_cp=args.enable_cp,
        enable_load=args.enable_load,
        enable_loops=args.enable_loops,
    )

    print(dataset.tokenizer.token_to_id)

    pad_collate_fn = PadCollate(pad_id=dataset.tokenizer.pad_token_id)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=pad_collate_fn
    )

    print(f"\nDataset size: {len(dataset)}")
    print(f"Vocabulary size: {dataset.vocab_size}")

    if len(dataset) > 0:
        print("\n\n3. Inspecting a Batch from the DataLoader\n")
        first_batch = next(iter(dataloader))
        print(f"Batch shape: {first_batch.shape}")
        decoded_text = dataset.tokenizer.decode(first_batch[0].tolist())
        print(f"\nDecoded text for one sample:\n{decoded_text}")
    else:
        print("\nNo samples generated, skipping batch inspection.")
    print("-" * 20)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Generate and inspect a dataset of synthetic assembly language programs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    func_group = parser.add_argument_group('Functionality Flags (Enable Instruction Sets)')
    func_group.add_argument("--enable-add-sub", action="store_true", help="Enable ADD and SUB instructions.")
    func_group.add_argument("--enable-cp", action="store_true", help="Enable CP (copy) instruction.")
    func_group.add_argument("--enable-load", action="store_true", help="Enable LOAD instruction.")
    func_group.add_argument("--enable-loops", action="store_true", help="Enable LOOP_START and LOOP_END instructions.")

    lang_group = parser.add_argument_group('Language and Simulator Parameters')
    lang_group.add_argument("--num-registers", type=int, default=4, help="Number of registers for the assembly language.")
    lang_group.add_argument("--modulus", type=int, default=16, help="Modulus for arithmetic operations.")

    gen_group = parser.add_argument_group('Program Generation Parameters')
    gen_group.add_argument("--max-program-len", type=int, default=15, help="Maximum length for generated programs.")
    gen_group.add_argument("--max-nesting-depth", type=int, default=3, help="Maximum nesting depth for loops.")
    gen_group.add_argument("--loop-dist-p", type=float, default=0.4, help="Parameter 'p' for binomial distribution of loop counts.")
    gen_group.add_argument("--termination-bias", type=float, default=0.6, help="Bias towards generating potentially loop-terminating instructions.")

    data_group = parser.add_argument_group('Dataset and Execution Parameters')
    data_group.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    data_group.add_argument("--num-samples", type=int, default=500, help="Total number of examples to generate.")
    data_group.add_argument("--batch-size", type=int, default=4, help="Batch size for the DataLoader.")
    data_group.add_argument("--max-exec-steps", type=int, default=30, help="Maximum steps to simulate program execution.")
    data_group.add_argument("--mode", type=str, default="direct_to_final", choices=["direct_to_final", "state_by_state"], help="Format of the output sequence.")
    data_group.add_argument('--include-initial-state', dest='include_initial_state', action='store_true', help="Prepend the initial state to the training example.")
    data_group.add_argument('--no-initial-state', dest='include_initial_state', action='store_false', help="Do not prepend the initial state.")
    parser.set_defaults(include_initial_state=True)

    parser.add_argument("--run-test", action="store_true", help="Run the hardcoded simulator test before generating the dataset.")

    args = parser.parse_args()

    if not any([args.enable_add_sub, args.enable_cp, args.enable_load, args.enable_loops]):
        parser.error("At least one instruction type must be enabled. Use flags like --enable-load, --enable-loops, etc.")

    main(args)
