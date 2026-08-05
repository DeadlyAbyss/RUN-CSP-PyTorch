import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import os
from tqdm import tqdm

from ..csp import Constraint_Language, CSP_Instance, max_2sat_language, is_language
from ..maxis_evaluation import PAPER_REPAIR, evaluate_maxis_candidates


def get_message_function(M):
    symmetric = np.allclose(M, M.T, rtol=1e-05, atol=1e-08)
    return Symmetric_Message_Network if symmetric else Message_Network


class Message_Network(nn.Module):
    def __init__(self, out_units, activation='linear'):
        super().__init__()
        self.out_units = out_units
        self.linear = nn.Linear(2 * out_units, 2 * out_units, bias=False)
        self.bn = nn.BatchNorm1d(2 * out_units)

    def forward(self, in_left, in_right):
        y = torch.cat([in_left, in_right], dim=1)
        y = self.linear(y)
        y = self.bn(y)
        msg_left = y[:, :self.out_units]
        msg_right = y[:, self.out_units:2 * self.out_units]
        return msg_left, msg_right


class Symmetric_Message_Network(nn.Module):
    def __init__(self, out_units, activation='linear'):
        super().__init__()
        self.out_units = out_units
        self.linear = nn.Linear(2 * out_units, out_units, bias=False)
        self.bn = nn.BatchNorm1d(out_units)

    def forward(self, in_left, in_right):
        in_lr = torch.cat([in_left, in_right], dim=1)
        in_rl = torch.cat([in_right, in_left], dim=1)
        y = torch.cat([in_lr, in_rl], dim=0)
        y = self.linear(y)
        y = self.bn(y)
        n_edges = in_right.size(0)
        msg_left = y[:n_edges]
        msg_right = y[n_edges:]
        return msg_left, msg_right


class RUN_CSP(nn.Module):
    def __init__(self, model_dir, language, state_size=128, device=None):
        super().__init__()
        self.model_dir = model_dir
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        self.language = language
        self.domain_size = language.domain_size
        self.domain = list(range(self.domain_size))
        self.state_size = state_size
        self._device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        for r, M in language.relation_matrices.items():
            self.register_buffer(f'relation_{r}', torch.from_numpy(M).float())

        self.message_networks = nn.ModuleDict({
            r: get_message_function(M)(state_size)
            for r, M in language.relation_matrices.items()
        })

        self.cell_normalize = nn.BatchNorm1d(state_size)
        self.cell_lstm = nn.LSTMCell(state_size, state_size)
        self.output_units = 1 if language.domain_size == 2 else language.domain_size
        self.cell_out_reduction = nn.Linear(state_size, self.output_units, bias=False)

        self.learning_rate = 0.001
        self.decay_steps = 2000
        self.decay_rate = 0.1

        self.to(self._device)
        if self._has_checkpoint():
            self.load_checkpoint('best')
        else:
            self.save_parameters()

    def _relation_tensors(self):
        return {r: getattr(self, f'relation_{r}') for r in self.language.relation_names}

    def _instance_to_tensors(self, instance, device):
        clauses_t = {}
        for r in self.language.relation_names:
            c = instance.clauses[r]
            if c.size == 0:
                clauses_t[r] = torch.zeros((0, 2), dtype=torch.long, device=device)
            else:
                clauses_t[r] = torch.from_numpy(c).long().to(device)
        degrees_t = torch.from_numpy(instance.degrees).long().to(device)
        return clauses_t, degrees_t

    def forward(self, clauses_t, degrees_t, n_variables, n_clauses, iterations):
        device = degrees_t.device
        dtype = next(self.parameters()).dtype

        deg = degrees_t.float().reshape(-1, 1).clamp(min=1e-12)

        idx_left = {r: clauses_t[r][:, 0:1] for r in self.language.relation_names}
        idx_right = {r: clauses_t[r][:, 1:2] for r in self.language.relation_names}

        var_states = torch.randn(n_variables, self.state_size, device=device, dtype=dtype)
        long_states = torch.zeros(n_variables, self.state_size, device=device, dtype=dtype)

        logits_list = []
        for _ in range(iterations):
            variable_input_tensors = []
            for r in self.language.relation_names:
                il = idx_left[r].squeeze(-1)
                ir = idx_right[r].squeeze(-1)
                n_edges_r = il.size(0)
                variable_in = torch.zeros(n_variables, self.state_size, device=device, dtype=dtype)
                if n_edges_r > 0:
                    clause_in_left = var_states[il]
                    clause_in_right = var_states[ir]
                    msg_left, msg_right = self.message_networks[r](clause_in_left, clause_in_right)
                    variable_in_left = torch.zeros(n_variables, self.state_size, device=device, dtype=dtype)
                    variable_in_right = torch.zeros(n_variables, self.state_size, device=device, dtype=dtype)
                    variable_in_left.index_add_(0, il, msg_left)
                    variable_in_right.index_add_(0, ir, msg_right)
                    variable_in = variable_in_left + variable_in_right
                variable_input_tensors.append(variable_in)

            rec = torch.stack(variable_input_tensors, dim=0).sum(dim=0)
            rec = rec / deg
            rec = self.cell_normalize(rec)
            var_states, long_states = self.cell_lstm(rec, (var_states, long_states))
            logits = self.cell_out_reduction(var_states)
            logits_list.append(logits)

        logits = torch.stack(logits_list, dim=1)
        if self.domain_size == 2:
            p = torch.sigmoid(logits)
            phi = torch.cat([1.0 - p, p], dim=2)
        else:
            phi = F.softmax(logits, dim=2)

        assignment = torch.argmax(phi, dim=2)
        relation_tensors = self._relation_tensors()
        edge_conflicts = {}
        relation_conflicts = []
        assignment_3d = assignment.unsqueeze(2)
        for r in self.language.relation_names:
            M = relation_tensors[r]
            il = idx_left[r].squeeze(-1)
            ir = idx_right[r].squeeze(-1)
            val_left = assignment_3d[il, :, :]
            val_right = assignment_3d[ir, :, :]
            val_clause = torch.cat([val_left, val_right], dim=2)
            valid = M[val_clause[:, :, 0], val_clause[:, :, 1]]
            conflicts = 1.0 - valid
            edge_conflicts[r] = conflicts
            relation_conflicts.append(conflicts[:, iterations - 1].sum())
        conflicts_total = torch.stack(relation_conflicts).sum()

        return {
            'phi': phi,
            'assignment': assignment,
            'conflicts': conflicts_total,
            'conflict_ratio': conflicts_total.float() / max(float(n_clauses), 1e-12),
            'edge_conflicts': edge_conflicts,
            'logits': logits,
        }

    def build_loss_per_iteration(self, out_dict, clauses_t, idx_left, idx_right, n_clauses, iterations):
        phi = out_dict['phi']
        relation_tensors = self._relation_tensors()
        device = phi.device
        dtype = phi.dtype
        n_variables = phi.size(0)
        all_phi = phi.reshape(n_variables, iterations * self.domain_size)

        relation_losses = []
        for r in self.language.relation_names:
            M = relation_tensors[r]
            il = idx_left[r].squeeze(-1)
            ir = idx_right[r].squeeze(-1)
            n_edges = il.size(0)
            if n_edges == 0:
                relation_losses.append(torch.zeros(iterations, device=device, dtype=dtype))
                continue
            phi_left = all_phi[il].reshape(n_edges, iterations, self.domain_size).reshape(-1, self.domain_size)
            phi_right = all_phi[ir].reshape(n_edges, iterations, self.domain_size).reshape(-1, self.domain_size)
            clause_relation_loss = (phi_left @ M * phi_right).sum(dim=1)
            clause_relation_loss = clause_relation_loss.reshape(n_edges, iterations).clamp(min=1e-12)
            relation_loss = -torch.log(clause_relation_loss)
            relation_loss = relation_loss.sum(dim=0)
            relation_losses.append(relation_loss)

        loss = torch.stack(relation_losses).sum(dim=0)
        loss = loss / max(float(n_clauses), 1e-12)
        discount = torch.full((iterations,), 0.95, device=device, dtype=dtype)
        exp = torch.arange(iterations - 1, -1, -1, device=device, dtype=dtype)
        factor = discount ** exp
        loss = factor * loss
        return loss

    def build_loss(self, out_dict, clauses_t, idx_left, idx_right, n_clauses, iterations):
        return self.build_loss_per_iteration(out_dict, clauses_t, idx_left, idx_right, n_clauses, iterations).sum()

    def get_optimizer(self, global_step=0):
        lr = self.learning_rate * (self.decay_rate ** (global_step // self.decay_steps))
        return torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)

    def train_step(self, instance, iterations, optimizer):
        self.train()
        clauses_t, degrees_t = self._instance_to_tensors(instance, self._device)
        n_variables = instance.n_variables
        n_clauses = instance.n_clauses
        idx_left = {r: clauses_t[r][:, 0:1] for r in self.language.relation_names}
        idx_right = {r: clauses_t[r][:, 1:2] for r in self.language.relation_names}

        out = self.forward(clauses_t, degrees_t, n_variables, n_clauses, iterations)
        loss = self.build_loss(out, clauses_t, idx_left, idx_right, n_clauses, iterations)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return out['conflict_ratio'].item()

    def train_epoch(self, instances, iterations):
        if not instances:
            raise ValueError("No training instances were supplied. Check the configured dataset path and file format.")
        optimizer = self.get_optimizer()
        conflict_ratios = []
        for instance in tqdm(instances, desc='Training'):
            cr = self.train_step(instance, iterations, optimizer)
            conflict_ratios.append(cr)
        mean_cr = float(np.mean(conflict_ratios))
        if np.isnan(mean_cr):
            mean_cr = 1.0
        return {'conflict_ratio': mean_cr}

    def predict(self, instance, iterations):
        self.eval()
        with torch.no_grad():
            clauses_t, degrees_t = self._instance_to_tensors(instance, self._device)
            out = self.forward(clauses_t, degrees_t, instance.n_variables, instance.n_clauses, iterations)
        assignment = out['assignment'].cpu().numpy()
        if assignment.ndim == 2:
            assignment = assignment[:, -1]
        return {
            'assignment': assignment,
            'conflicts': out['conflicts'].item(),
            'conflict_ratio': out['conflict_ratio'].item(),
            'phi': out['phi'].cpu().numpy(),
            'edge_conflicts': {r: e.cpu().numpy() for r, e in out['edge_conflicts'].items()},
        }

    def predict_boosted(self, instance, iterations, attempts):
        combined = CSP_Instance.merge([instance] * attempts)
        output_dict = self.predict(combined, iterations)

        phi = output_dict['phi']
        phi = np.reshape(phi, (attempts, instance.n_variables, iterations, instance.language.domain_size))
        assignments = np.argmax(phi, axis=3)

        conf = np.zeros((attempts, iterations), dtype=np.int64)
        for r in instance.language.relation_names:
            edge_conf = output_dict['edge_conflicts'][r]
            edge_conf = np.reshape(edge_conf, (attempts, len(instance.clauses[r]), iterations))
            conf += np.int64(np.sum(edge_conf, axis=1))

        best = np.unravel_index(np.argmin(conf), conf.shape)
        best_assignment = assignments[best[0], :, best[1]]
        best_conflicts = conf[best]
        best_conflict_ratio = best_conflicts / max(instance.n_clauses, 1)
        return {
            'assignment': best_assignment,
            'conflicts': best_conflicts,
            'conflict_ratio': best_conflict_ratio,
            'all_assignments': assignments,
            'all_conflicts': conf,
            'all_phi': phi,
        }

    def save_checkpoint(self, name='best'):
        path = os.path.join(self.model_dir, f'model_{name}.pt')
        torch.save(self.state_dict(), path)
        print("Model saved in file: %s" % path)

    def load_checkpoint(self, name='best'):
        path = os.path.join(self.model_dir, f'model_{name}.pt')
        self.load_state_dict(torch.load(path, map_location=self._device))
        print("Model loaded from: %s" % path)

    def _has_checkpoint(self):
        return os.path.exists(os.path.join(self.model_dir, 'model_best.pt'))

    def save_parameters(self):
        with open(os.path.join(self.model_dir, 'parameters.json'), 'w') as f:
            json.dump({'state_size': self.state_size}, f)
        self.language.save(os.path.join(self.model_dir, 'language.json'))

    @staticmethod
    def load(model_dir, device=None):
        with open(os.path.join(model_dir, 'parameters.json'), 'r') as f:
            parameters = json.load(f)
        state_size = parameters['state_size']
        language = Constraint_Language.load(os.path.join(model_dir, 'language.json'))
        return RUN_CSP(model_dir, language, state_size=state_size, device=device)


class Coloring_Network(RUN_CSP):
    def __init__(self, model_dir, colors=3, state_size=128, device=None):
        super().__init__(model_dir, Constraint_Language.get_coloring_language(colors), state_size=state_size, device=device)


class Max_2SAT_Network(RUN_CSP):
    def __init__(self, model_dir, state_size=128, device=None):
        super().__init__(model_dir, max_2sat_language, state_size=state_size, device=device)


class Max_IS_Network(RUN_CSP):
    def __init__(self, model_dir, kappa=1.0, state_size=128, device=None):
        self.kappa = kappa
        super().__init__(model_dir, is_language, state_size=state_size, device=device)

    def build_loss(self, out_dict, clauses_t, idx_left, idx_right, n_clauses, iterations):
        is_loss = self.build_loss_per_iteration(out_dict, clauses_t, idx_left, idx_right, n_clauses, iterations)
        device = out_dict['phi'].device
        dtype = out_dict['phi'].dtype
        discount = torch.full((iterations,), 0.95, device=device, dtype=dtype)
        exp = torch.arange(iterations - 1, -1, -1, device=device, dtype=dtype)
        factor = discount ** exp
        p_selected = out_dict['phi'][:, :, 1]
        max_loss = factor * (1.0 - p_selected.mean(dim=0))
        k = torch.tensor(self.kappa, device=device, dtype=dtype)
        loss = (k + is_loss) * (1.0 + max_loss)
        return loss.sum()

    def forward(self, clauses_t, degrees_t, n_variables, n_clauses, iterations):
        out = super().forward(clauses_t, degrees_t, n_variables, n_clauses, iterations)
        assignment = out['assignment']
        size_IS = (assignment[:, -1] > 0).long().sum().float()
        out['size_IS'] = size_IS
        out['IS_ratio'] = size_IS / max(float(n_variables), 1e-12)
        out['corrected_ratio'] = (size_IS - out['conflicts'].float()) / max(float(n_variables), 1e-12)
        return out

    def train_epoch(self, instances, iterations, accumulation_steps=1):
        self.train()
        optimizer = self.get_optimizer()
        conflict_ratios = []
        is_ratios = []
        corrected_ratios = []
        optimizer.zero_grad()
        for i, batch in enumerate(tqdm(instances, desc='Training')):
            clauses_t, degrees_t = self._instance_to_tensors(batch, self._device)
            n_variables = batch.n_variables
            n_clauses = batch.n_clauses
            idx_left = {r: clauses_t[r][:, 0:1] for r in self.language.relation_names}
            idx_right = {r: clauses_t[r][:, 1:2] for r in self.language.relation_names}
            out = self.forward(clauses_t, degrees_t, n_variables, n_clauses, iterations)
            loss = self.build_loss(out, clauses_t, idx_left, idx_right, n_clauses, iterations)
            if accumulation_steps > 1:
                loss = loss / accumulation_steps
            loss.backward()
            conflict_ratios.append(out['conflict_ratio'].item())
            is_ratios.append(out['IS_ratio'].item())
            corrected_ratios.append(out['corrected_ratio'].item())
            if (i + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        if len(instances) % accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            optimizer.step()
        return {
            'conflict_ratio': np.mean(conflict_ratios),
            'is_ratio': np.mean(is_ratios),
            'corrected_ratio': np.mean(corrected_ratios),
        }

    def predict_boosted_and_corrected(
        self,
        instance,
        iterations,
        attempts,
        maxis_eval_mode=PAPER_REPAIR,
        attempt_offset=0,
    ):
        output_dict = self.predict_boosted(instance, iterations=iterations, attempts=attempts)
        result = evaluate_maxis_candidates(
            output_dict['all_assignments'],
            instance.clauses.get('NAND'),
            selected_probabilities=output_dict['all_phi'],
            evaluation_mode=maxis_eval_mode,
            attempt_offset=attempt_offset,
        )
        result.update({
            'conflicts': int(result['repaired_conflict_edges']),
            'conflict_ratio': (
                float(result['repaired_conflict_edges'])
                / max(instance.n_clauses, 1)
            ),
            'is_ratio': float(result['repaired_size']) / max(instance.n_variables, 1),
            'is_size': int(result['repaired_size']),
        })
        return result

    @staticmethod
    def load(model_dir, device=None):
        with open(os.path.join(model_dir, 'parameters.json'), 'r') as f:
            parameters = json.load(f)
        state_size = parameters['state_size']
        language = Constraint_Language.load(os.path.join(model_dir, 'language.json'))
        return Max_IS_Network(model_dir, state_size=state_size, device=device)
