# src/features.py

import networkit as nk
import numpy as np
import pandas as pd

def in_out_degree_centrality_nk(G):

    # Directed adjacency matrix (sparse)
    A = nk.algebraic.adjacencyMatrix(G, matrixType="sparse")

    # Out-degree: row sums
    out_degree = np.array(A.sum(axis=1)).flatten()

    # In-degree: column sums
    in_degree = np.array(A.sum(axis=0)).flatten()

    return in_degree, out_degree


def hits_nk(G, max_iter=100, tol=1e-9):
    n = G.numberOfNodes()

    # Directed adjacency matrix
    A = nk.algebraic.adjacencyMatrix(G, matrixType="sparse")

    # Initial vectors
    authority = np.ones(n)
    hub = np.ones(n)

    for _ in range(max_iter):
        authority_new = A.transpose().dot(hub)
        hub_new = A.dot(authority_new)

        # Normalize
        authority_new /= np.linalg.norm(authority_new)
        hub_new /= np.linalg.norm(hub_new)

        # Convergence check
        if (
            np.linalg.norm(authority - authority_new) < tol
            and np.linalg.norm(hub - hub_new) < tol
        ):
            break

        authority, hub = authority_new, hub_new

    return authority, hub


def compute_all_centralities(G):
    """
    Compute selected centralities on graph G.
    Returns a dict of numpy arrays indexed by node id.
    """

    # Degree centrality (raw degree)
    deg = nk.centrality.DegreeCentrality(G)
    deg.run()
    degree = np.array(deg.scores())

    # In / Out degree
    in_degree, out_degree = in_out_degree_centrality_nk(G)

    # Eigenvector centrality
    ec = nk.centrality.EigenvectorCentrality(G)
    ec.run()
    eigen = np.array(ec.scores())

    # HITS
    authority, hub = hits_nk(G)

    # Betweenness
    btwn = nk.centrality.Betweenness(G)
    btwn.run()
    betweenness = np.array(btwn.scores())

    return {
        "degree": degree,
        "in_degree": in_degree,
        "out_degree": out_degree,
        "eigen": eigen,
        "authority": authority,
        "hub": hub,
        "betweenness": betweenness
    }

def compute_centrality_features(G):

    features = pd.DataFrame(columns = ['A_degree', 'A_in_degree', 'A_out_degree', 'A_eigen', 'A_hub', 'A_betweenness',
                                    'B_degree', 'B_in_degree', 'B_out_degree', 'B_eigen', 'B_authority', 'B_betweenness'])

    # Copy edge list to avoid iterator issues
    edges = [(u, v, G.weight(u, v)) for u, v in G.iterEdges() if u != v]

    for u, v, w in edges:

        # Remove edge A → B
        if G.hasEdge(u, v):
            G.removeEdge(u, v)

        # Compute centralities on modified graph
        C = compute_all_centralities(G)

        # Feature vector for pair A -> B
        new_row = [{
            'A_degree': C["degree"][u],
            'A_in_degree': C["in_degree"][u],
            'A_out_degree': C["out_degree"][u],
            'A_eigen': C["eigen"][u],
            'A_hub': C["hub"][u],
            'A_betweenness': C["betweenness"][u],

            'B_degree': C["degree"][v],
            'B_in_degree': C["in_degree"][v],
            'B_out_degree': C["out_degree"][v],
            'B_eigen': C["eigen"][v],
            'B_authority': C["authority"][v],
            'B_betweenness': C["betweenness"][v],

            'Class': w
        }]

        features = pd.concat([features, pd.DataFrame(new_row)], ignore_index=True)

        # Restore edge
        G.addEdge(u, v, w)

    return features