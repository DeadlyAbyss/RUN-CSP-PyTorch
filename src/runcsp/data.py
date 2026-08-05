import numpy as np
import networkx as nx
import os
from pathlib import Path
from tqdm import tqdm


def load_dimacs_graph(path):
    f = open(path, 'r')
    g = nx.Graph()
    for line in f:
        s = line.split()
        if s[0] == 'p':
            g.add_nodes_from(range(int(s[2])))
        elif s[0] == 'e':
            if len(s) == 4:
                g.add_edge(int(s[1]) - 1, int(s[2]) - 1, weight=int(s[3]))
            else:
                g.add_edge(int(s[1]) - 1, int(s[2]) - 1)
    f.close()
    return g


def write_dimacs_graph(graph, path):
    f = open(path, 'w')
    f.write(f'p edge {graph.number_of_nodes()} {graph.number_of_edges()}\n')
    for u, v in graph.edges():
        f.write(f'e {int(u)+1} {int(v)+1}\n')
    f.close()


def load_graphs(path):
    if not os.path.isdir(path):
        print("Data directory does not exist: {}".format(os.path.abspath(path)))
        return [], []
    paths = sorted(Path(path).rglob("*.dimacs"))
    paths = [str(p) for p in paths]
    if not paths:
        print("No .dimacs files found under {}.".format(os.path.abspath(path)))
        return [], []
    graphs = [load_dimacs_graph(p) for p in tqdm(paths)]
    names = [os.path.basename(p) for p in paths]
    return names, graphs


def load_dimacs_cnf(path, weighted=False):
    file = open(path, 'r')
    f = []
    if weighted:
        weights = []
    for line in file:
        s = line.split()
        if not s[0] == 'c' and not s[0] == 'p':
            assert s[-1] == '0'
            if weighted:
                weight = int(s[0])
                weights.append(weight)
                clause = [int(l) for l in s[1:-1]]
            else:
                clause = [int(l) for l in s[:-1]]
            f.append(clause)
    file.close()
    if weighted:
        return f, weights
    else:
        return f


def write_dimacs_cnf(f, path):
    file = open(path, 'w')
    num_v = np.max([np.max(np.abs(clause)) for clause in f])
    num_c = len(f)
    file.write(f'p cnf {num_v} {num_c}\n')
    for clause in f:
        line = ''
        for l in clause:
            line += f'{l} '
        line += '0\n'
        file.write(line)
    file.close()
    return f


def load_formulas(path, weighted=False):
    if not os.path.isdir(path):
        print("Data directory does not exist: {}".format(os.path.abspath(path)))
        norm = path.replace("\\", "/").rstrip("/")
        if "2SAT" in norm and "2SAT_100_Train" not in norm and "2SAT_800_Eval" not in norm:
            print("Expected a dataset directory such as 2SAT_100_Train or 2SAT_800_Eval.")
        return [], []
    ext = "wcnf" if weighted else "cnf"
    paths = sorted(Path(path).rglob("*." + ext))
    paths = [str(p) for p in paths]
    if not paths:
        print("No .{} files found under {}.".format(ext, os.path.abspath(path)))
        return [], []
    formulas = [load_dimacs_cnf(p, weighted) for p in tqdm(paths)]
    names = [os.path.basename(p) for p in paths]
    return names, formulas
