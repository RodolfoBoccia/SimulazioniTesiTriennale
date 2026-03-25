import random
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def calculate_edge_weight(p_success):
    tti = 0.5  # Numerologia 5G 30kHz (ms)

    # COMPONENTE STOCASTICA (SCHEDULING)
    # np.random.geometric restituisce il numero di tentativi fino al successo
    num_frames = np.random.geometric(p=p_success)
    scheduling_delay = num_frames * tti

    # RUMORE
    noise = np.random.exponential(scale=0.2)
    weight = scheduling_delay + noise
    return weight

def plot_mec_graph(alpha, p):
    # Creazione del grafo
    graph = nx.Graph()

    # Generazione di 36 nodi con posizioni regolari su un'area di circa 10x10 km
    num_nodes = 36
    width = 10  # Dimensione orizzontale
    height = 10  # Dimensione verticale
    grid_size = int(np.ceil(np.sqrt(num_nodes)))  # Determina il numero di nodi per riga e colonna
    x_coords = np.linspace(0, width, grid_size)
    y_coords = np.linspace(0, height, grid_size)

    # Generazione delle posizioni regolari
    positions = {}
    node_id = 1
    for x in x_coords:
        for y in y_coords:
            if node_id > num_nodes:
                break
            positions[node_id] = (x, y)
            node_id += 1

    # Aggiungi i nodi al grafo con i loro attributi
    for node in positions.keys():
        # Media 0.3, Deviazione standard 0.1
        val = np.random.normal(0.4, 0.2)
        # Forza il valore nell'intervallo [0.1, 0.6]
        clipped_val = np.clip(val, 0.1, 0.6)
        graph.add_node(node, Rate=abs(random.betavariate(alpha, 2)), Usage=clipped_val)

    # Creazione di archi tra nodi adiacenti e diagonali
    edges = []
    for i, (node1, pos1) in enumerate(positions.items()):
        for j, (node2, pos2) in enumerate(positions.items()):
            if i >= j:
                continue
            distance = np.linalg.norm(np.array(pos1) - np.array(pos2))
            max_distance = (width / (grid_size - 1)) * 1.5  # Permetti adiacenze diagonali
            if distance <= max_distance:
                weight = calculate_edge_weight(p)
                edges.append((node1, node2, weight))

    # Aggiungi gli archi al grafo con i pesi
    for u, v, w in edges:
        graph.add_edge(u, v, weight=w)

    return graph, positions


def generate_random_path(G, length):
    while True:
        path = []
        current_node = random.choice(list(G.nodes))
        path.append(current_node)

        for _ in range(length - 1):
            neighbors = [n for n in G.neighbors(current_node) if n not in path]
            if not neighbors:  # Nessun vicino disponibile
                break
            current_node = random.choice(neighbors)
            path.append(current_node)

        if len(path) == length:  # Se il percorso ha la lunghezza desiderata, restituiscilo
            return path


def calculate_distances_single_migration(G, path):
    distances = {}
    # Calcolo per i primi 5 nodi
    first_node = path[0]
    if first_node is not None:
        for i in range(1, 6):
            if path[i] is not None:
                dist = nx.shortest_path_length(G, source=first_node, target=path[i])
                distances[path[i]] = dist
    # Calcolo per i nodi precedenti e successivi al decimo (in questo caso il nodo in posizione 12)
    tenth_node = path[12]
    if tenth_node is not None:
        for i in range(6, 18):
            if i == 12:
                continue
            if path[i] is not None:
                dist = nx.shortest_path_length(G, source=tenth_node, target=path[i])
                if path[i] not in distances or dist < distances[path[i]]:
                    distances[path[i]] = dist
    # Conta delle distanze in un dizionario
    distance_counts = {}
    for dist in distances.values():
        if dist not in distance_counts:
            distance_counts[dist] = 0
        distance_counts[dist] += 1

    # Creazione del vettore: all'indice i mettiamo il conteggio della distanza i
    if distance_counts:
        max_dist = max(distance_counts.keys())
    else:
        max_dist = 0

    # Inizializziamo il vettore con zeri dalla distanza 0 a max_dist
    vector = [0] * (max_dist + 1)
    for d, count in distance_counts.items():
        vector[d] = count

    return vector


def calculate_distances_double_migration(G, path):
    distances = {}

    # Calcolo dal nodo 1 ai 3 successivi
    first_node = path[0]
    if first_node is not None:
        for i in range(1, 4):
            if i < len(path) and path[i] is not None:
                dist = nx.shortest_path_length(G, source=first_node, target=path[i])
                distances[path[i]] = dist

    # Calcolo dal nodo 8 ai 3 precedenti e successivi
    eighth_node = path[7]
    if eighth_node is not None:
        for i in range(4, 11):
            if i != 7 and i < len(path) and path[i] is not None:
                dist = nx.shortest_path_length(G, source=eighth_node, target=path[i])
                if path[i] not in distances or dist < distances[path[i]]:
                    distances[path[i]] = dist

    # Calcolo dal nodo 15 ai 3 precedenti e successivi
    fifteenth_node = path[14]
    if fifteenth_node is not None:
        for i in range(11, 18):
            if i != 14 and i < len(path) and path[i] is not None:
                dist = nx.shortest_path_length(G, source=fifteenth_node, target=path[i])
                if path[i] not in distances or dist < distances[path[i]]:
                    distances[path[i]] = dist

    # Conta delle distanze in un dizionario
    distance_counts = {}
    for dist in distances.values():
        if dist not in distance_counts:
            distance_counts[dist] = 0
        distance_counts[dist] += 1

    # Creazione del vettore: all'indice i mettiamo il conteggio della distanza i
    if distance_counts:
        max_dist = max(distance_counts.keys())
    else:
        max_dist = 0

    vector = [0] * (max_dist + 1)
    for d, count in distance_counts.items():
        vector[d] = count

    return vector



def calculate_distances_triple_migration(G, path):
    distances = {}

    # Calcolo dal nodo 1 ai 2 successivi
    first_node = path[0]
    if first_node is not None:
        for i in range(1, 3):
            if i < len(path) and path[i] is not None:
                dist = nx.shortest_path_length(G, source=first_node, target=path[i])
                distances[path[i]] = dist

    # Calcolo dal nodo 6 ai 2 precedenti e successivi
    sixth_node = path[5]
    if sixth_node is not None:
        for i in range(3, 8):
            if i != 5 and i < len(path) and path[i] is not None:
                dist = nx.shortest_path_length(G, source=sixth_node, target=path[i])
                if path[i] not in distances or dist < distances[path[i]]:
                    distances[path[i]] = dist

    # Calcolo dal nodo 11 ai 2 precedenti e successivi
    eleventh_node = path[10]
    if eleventh_node is not None:
        for i in range(8, 13):
            if i != 10 and i < len(path) and path[i] is not None:
                dist = nx.shortest_path_length(G, source=eleventh_node, target=path[i])
                if path[i] not in distances or dist < distances[path[i]]:
                    distances[path[i]] = dist

    # Calcolo dal nodo 16 ai 2 precedenti e successivi
    sixteenth_node = path[15]
    if sixteenth_node is not None:
        for i in range(13, 18):
            if i != 15 and i < len(path) and path[i] is not None:
                dist = nx.shortest_path_length(G, source=sixteenth_node, target=path[i])
                if path[i] not in distances or dist < distances[path[i]]:
                    distances[path[i]] = dist

    # Conta delle distanze in un dizionario
    distance_counts = {}
    for dist in distances.values():
        if dist not in distance_counts:
            distance_counts[dist] = 0
        distance_counts[dist] += 1

    # Creazione del vettore: all'indice i mettiamo il conteggio della distanza i
    if distance_counts:
        max_dist = max(distance_counts.keys())
    else:
        max_dist = 0

    vector = [0] * (max_dist + 1)
    for d, count in distance_counts.items():
        vector[d] = count

    return vector



def best_maximum_single_migration(G, start_node, path):
    best_node = None
    min_cost = float('inf')
    best_cost_to_optimal = None
    best_avg_cost_to_targets = None
    best_max_delay = float('inf')
    best_avg_cost_to_targets = float('inf')
    target_nodes = path[7:18]  # Nodi dall'8 al 18 inclusi
    for x in G.nodes:
        max_delay = 0
        costs_to_targets = []
        for target in target_nodes:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay:
                max_delay = cost_to_target
        if max_delay < best_max_delay and G.nodes[x]['Usage'] <= 0.7:
            best_max_delay = max_delay
            best_node = x
            best_cost_to_targets = costs_to_targets
            best_cost_to_optimal = 1 * nx.dijkstra_path_length(G, source=start_node, target=x, weight='weight')
    for node in path[0:7]:
        temp = nx.dijkstra_path_length(G, source=path[0], target=node, weight='weight')
        best_cost_to_targets.append(temp)
        if temp > best_max_delay:
            best_max_delay = temp
    min_cost = np.mean(best_cost_to_targets)

    # Calcolo del jitter come differenze tra ritardi consecutivi
    jitter = 0
    if len(best_cost_to_targets) > 1:
        jitter = np.mean(
            [abs(best_cost_to_targets[i] - best_cost_to_targets[i - 1]) for i in range(1, len(best_cost_to_targets))])


    return best_node, best_cost_to_optimal, min_cost, best_max_delay, jitter


def best_maximum_double_migration(G, start_node, path):
    best_node = [None, None]
    min_cost = float('inf')
    best_cost_to_optimal = [float('inf'), float('inf')]
    best_avg_cost_to_targets = None
    best_max_delay = float('inf')
    best_avg_cost_to_targets = float('inf')
    best_jitter = float('inf')
    target_nodes_group1 = path[4:11]  # Nodi dal 10 al 18 inclusi
    best_cost_to_targets = [float('inf'), float('inf')]
    vettore_jitter = []

    for x in G.nodes:
        max_delay_first = 0
        costs_to_targets = []
        for target in target_nodes_group1:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_first:
                max_delay_first = cost_to_target
        if max_delay_first < best_max_delay and G.nodes[x]['Usage'] <= 0.7:
            best_max_delay = max_delay_first
            best_node[0] = x
            best_cost_to_targets[0] = np.mean(costs_to_targets)
            best_cost_to_optimal[0] = 1 * nx.dijkstra_path_length(G, source=start_node, target=x, weight='weight')

    target_nodes_group2 = path[11:18]
    best_max_delay_2 = float('inf')

    for x in G.nodes:
        max_delay_second = 0
        costs_to_targets = []
        for target in target_nodes_group2:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_second:
                max_delay_second = cost_to_target

        if max_delay_second < best_max_delay_2 and G.nodes[x]['Usage'] <= 0.7:
            best_max_delay_2 = max_delay_second
            best_node[1] = x
            best_cost_to_targets[1] = np.mean(costs_to_targets)
            best_cost_to_optimal[1] = 1 * nx.dijkstra_path_length(G, source=best_node[0], target=x, weight='weight')

    best_max_delay = max(best_max_delay, best_max_delay_2)

    for t in target_nodes_group1:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[0], target=t, weight='weight'))
    for t in target_nodes_group2:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[1], target=t, weight='weight'))

    avg = []
    for node in path[0:4]:
        temp = nx.dijkstra_path_length(G, source=path[0], target=node, weight='weight')
        avg.append(temp)
        vettore_jitter.append(temp)
        if temp > best_max_delay:
            best_max_delay = temp
    avg = np.mean(avg)
    best_cost_to_targets.append(avg)
    total_cost_to_optimals = best_cost_to_optimal[0] + best_cost_to_optimal[1]
    min_cost = np.mean(best_cost_to_targets)

    # Calcolo del jitter per il primo gruppo:
    # Ricostruiamo i ritardi dal nodo scelto per i target di group1
    jitter = np.mean([abs(vettore_jitter[i] - vettore_jitter[i - 1]) for i in range(1, len(vettore_jitter))])


    return best_node, total_cost_to_optimals , min_cost, best_max_delay, jitter


def best_maximum_triple_migration(G, start_node, path):
    best_node = [None, None, None]
    min_cost = float('inf')
    best_cost_to_optimal = [float('inf'), float('inf'), float('inf')]
    best_avg_cost_to_targets = None
    best_max_delay = float('inf')
    best_avg_cost_to_targets = float('inf')
    target_nodes_group1  = path[3:8]  # Nodi dal 10 al 18 inclusi
    best_cost_to_targets = [float('inf'), float('inf'), float('inf')]
    vettore_jitter = []

    for x in G.nodes:
        max_delay_first = 0
        costs_to_targets = []
        for target in target_nodes_group1 :
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_first:
                max_delay_first = cost_to_target
        if max_delay_first < best_max_delay and G.nodes[x]['Usage'] <= 0.7:
            best_max_delay = max_delay_first
            best_node[0] = x
            best_cost_to_targets[0] = np.mean(costs_to_targets)
            best_cost_to_optimal[0] = 1 * nx.dijkstra_path_length(G, source=start_node, target=x, weight='weight')

    target_nodes_group2  = path[8:13]
    best_max_delay_2 = float('inf')

    for x in G.nodes:
        max_delay_second = 0
        costs_to_targets = []
        for target in target_nodes_group2 :
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_second:
                max_delay_second = cost_to_target

        if max_delay_second < best_max_delay_2 and G.nodes[x]['Usage'] <= 0.7:
            best_max_delay_2 = max_delay_second
            best_node[1] = x
            best_cost_to_targets[1] = np.mean(costs_to_targets)
            best_cost_to_optimal[1] = 1 * nx.dijkstra_path_length(G, source=best_node[0], target=x, weight='weight')

    target_nodes_group3  = path[13:18]
    best_max_delay_3 = float('inf')

    for x in G.nodes:
        max_delay_third = 0
        costs_to_targets = []
        for target in target_nodes_group3 :
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_third:
                max_delay_third = cost_to_target
        if max_delay_third < best_max_delay_3 and G.nodes[x]['Usage'] <= 0.7:
            best_max_delay_3 = max_delay_third
            best_node[2] = x
            best_cost_to_targets[2] = np.mean(costs_to_targets)
            best_cost_to_optimal[2] = 1 * nx.dijkstra_path_length(G, source=best_node[1], target=x, weight='weight')

    best_max_delay = max(best_max_delay, best_max_delay_2, best_max_delay_3)

    for t in target_nodes_group1:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[0], target=t, weight='weight'))
    for t in target_nodes_group2:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[1], target=t, weight='weight'))
    for t in target_nodes_group3:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[2], target=t, weight='weight'))

    avg = []
    for node in path[0:3]:
        temp = nx.dijkstra_path_length(G, source=path[0], target=node, weight='weight')
        vettore_jitter.append(temp)
        avg.append(temp)
        if temp > best_max_delay:
            best_max_delay = temp
    avg = np.mean(avg)
    best_cost_to_targets.append(avg)
    total_cost_to_optimals = best_cost_to_optimal[0] + best_cost_to_optimal[1] + best_cost_to_optimal[2]
    min_cost = np.mean(best_cost_to_targets)

    jitter = np.mean([abs(vettore_jitter[i] - vettore_jitter[i - 1]) for i in range(1, len(vettore_jitter))])


    return best_node, total_cost_to_optimals , min_cost, best_max_delay, jitter


def best_total_single_migration(G, start_node, path):
    best_node = None
    min_cost = float('inf')
    best_cost_to_optimal = None
    best_avg_cost_to_targets = None
    best_max_delay = float('inf')
    best_avg_cost_to_targets = float('inf')
    target_nodes = path[7:18]  # Nodi dall'8 al 18 inclusi
    best_total = float('inf')

    for x in G.nodes:
        max_delay = 0
        costs_to_targets = []
        for target in target_nodes:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            migration_cost = nx.dijkstra_path_length(G, source=start_node, target=x, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay:
                max_delay =  cost_to_target
        if 1.3 * max_delay + migration_cost <= best_total and G.nodes[x]['Usage'] <= 0.7:
            best_total = migration_cost + 1.3 * max_delay
            best_max_delay = max_delay
            best_node = x
            best_cost_to_targets = costs_to_targets
            best_cost_to_optimal = 1 * migration_cost
    for node in path[0:7]:
        temp = nx.dijkstra_path_length(G, source=path[0], target=node, weight='weight')
        best_cost_to_targets.append(temp)
        if temp > best_max_delay:
            best_max_delay = temp
    min_cost = np.mean(best_cost_to_targets)

    jitter = 0
    if len(best_cost_to_targets) > 1:
        jitter = np.mean(
            [abs(best_cost_to_targets[i] - best_cost_to_targets[i - 1]) for i in range(1, len(best_cost_to_targets))])


    return best_node, best_cost_to_optimal, min_cost, best_max_delay, jitter


def best_total_double_migration(G, start_node, path):
    best_node = [None, None]
    min_cost = float('inf')
    best_cost_to_optimal = [float('inf'), float('inf')]
    best_avg_cost_to_targets = None
    best_max_delay = float('inf')
    best_avg_cost_to_targets = float('inf')
    target_nodes_group1 = path[4:11]  # Nodi dal 10 al 18 inclusi
    best_cost_to_targets = [float('inf'), float('inf')]
    best_total = float('inf')
    vettore_jitter = []

    for x in G.nodes:
        max_delay_first = 0
        costs_to_targets = []
        for target in target_nodes_group1:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            migration_cost = nx.dijkstra_path_length(G, source=start_node, target=x, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_first:
                max_delay_first = cost_to_target
        if 1.3 * max_delay_first + migration_cost <= best_total and G.nodes[x]['Usage'] <= 0.7:
            best_total = migration_cost + 1.3 * max_delay_first
            best_max_delay = max_delay_first
            best_node[0] = x
            best_cost_to_targets[0] = np.mean(costs_to_targets)
            best_cost_to_optimal[0] = 1 * migration_cost

    target_nodes_group2 = path[11:18]
    best_max_delay_2 = float('inf')
    best_total = float('inf')

    for x in G.nodes:
        max_delay_second = 0
        costs_to_targets = []
        for target in target_nodes_group2:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            migration_cost = nx.dijkstra_path_length(G, source=best_node[0], target=x, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_second:
                max_delay_second = cost_to_target
        if 1.3 * max_delay_second + migration_cost <= best_total and G.nodes[x]['Usage'] <= 0.7:
            best_total = migration_cost + 1.3 * max_delay_second
            best_max_delay_2 = max_delay_second
            best_node[1] = x
            best_cost_to_targets[1] = np.mean(costs_to_targets)
            best_cost_to_optimal[1] = 1 * migration_cost

    best_max_delay = max(best_max_delay, best_max_delay_2)

    for t in target_nodes_group1:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[0], target=t, weight='weight'))
    for t in target_nodes_group2:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[1], target=t, weight='weight'))

    avg = []
    for node in path[0:4]:
        temp = nx.dijkstra_path_length(G, source=path[0], target=node, weight='weight')
        vettore_jitter.append(temp)
        avg.append(temp)
        if temp > best_max_delay:
            best_max_delay = temp
    avg = np.mean(avg)
    best_cost_to_targets.append(avg)
    total_cost_to_optimals = best_cost_to_optimal[0] + best_cost_to_optimal[1]
    min_cost = np.mean(best_cost_to_targets)

    jitter = np.mean([abs(vettore_jitter[i] - vettore_jitter[i - 1]) for i in range(1, len(vettore_jitter))])

    return best_node, total_cost_to_optimals, min_cost, best_max_delay, jitter


def best_avg_triple_migration(G, start_node, path):
    best_node = [None, None, None]
    min_cost = float('inf')
    best_cost_to_optimal = [float('inf'), float('inf'), float('inf')]
    best_avg_cost_to_targets = None
    best_max_delay = float('inf')
    best_avg_cost_to_targets = float('inf')
    target_nodes_group1 = path[3:8]  # Nodi dal 10 al 18 inclusi
    best_cost_to_targets = [float('inf'), float('inf'), float('inf')]
    best_total = float('inf')
    vettore_jitter = []

    for x in G.nodes:
        max_delay_first = 0
        costs_to_targets = []
        for target in target_nodes_group1:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            migration_cost = nx.dijkstra_path_length(G, source=start_node, target=x, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_first:
                max_delay_first = cost_to_target
        if 1.3 * max_delay_first + migration_cost <= best_total and G.nodes[x]['Usage'] <= 0.7:
            best_total = migration_cost + 1.3 * max_delay_first
            best_max_delay = max_delay_first
            best_node[0] = x
            best_cost_to_targets[0] = np.mean(costs_to_targets)
            best_cost_to_optimal[0] = 1 * migration_cost

    target_nodes_group2 = path[8:13]
    best_max_delay_2 = float('inf')
    best_total = float('inf')

    for x in G.nodes:
        max_delay_second = 0
        costs_to_targets = []
        for target in target_nodes_group2:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            migration_cost = nx.dijkstra_path_length(G, source=best_node[0], target=x, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_second:
                max_delay_second = cost_to_target
        if 1.3 * max_delay_second + migration_cost <= best_total and G.nodes[x]['Usage'] <= 0.7:
            best_total = migration_cost + 1.3 * max_delay_second
            best_max_delay_2 = max_delay_second
            best_node[1] = x
            best_cost_to_targets[1] = np.mean(costs_to_targets)
            best_cost_to_optimal[1] = 1 * migration_cost

    target_nodes_group3 = path[13:18]
    best_max_delay_3 = float('inf')
    best_total = float('inf')

    for x in G.nodes:
        max_delay_third = 0
        costs_to_targets = []
        for target in target_nodes_group3:
            cost_to_target = nx.dijkstra_path_length(G, source=x, target=target, weight='weight')
            migration_cost = nx.dijkstra_path_length(G, source=best_node[1], target=x, weight='weight')
            costs_to_targets.append(cost_to_target)
            if cost_to_target > max_delay_third:
                max_delay_third = cost_to_target
        if 1.3 * max_delay_third + migration_cost <= best_total and G.nodes[x]['Usage'] <= 0.7:
            best_total = migration_cost + 1.3 * max_delay_third
            best_max_delay_3 = max_delay_third
            best_node[2] = x
            best_cost_to_targets[2] = np.mean(costs_to_targets)
            best_cost_to_optimal[2] = 1 * migration_cost

    best_max_delay = max(best_max_delay, best_max_delay_2, best_max_delay_3)

    for t in target_nodes_group1:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[0], target=t, weight='weight'))
    for t in target_nodes_group2:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[1], target=t, weight='weight'))
    for t in target_nodes_group3:
        vettore_jitter.append(nx.dijkstra_path_length(G, source=best_node[2], target=t, weight='weight'))


    avg = []
    for node in path[0:3]:
        temp = nx.dijkstra_path_length(G, source=path[0], target=node, weight='weight')
        vettore_jitter.append(temp)
        avg.append(temp)
        if temp > best_max_delay:
            best_max_delay = temp
    avg = np.mean(avg)
    best_cost_to_targets.append(avg)
    total_cost_to_optimals = best_cost_to_optimal[0] + best_cost_to_optimal[1] + best_cost_to_optimal[2]
    min_cost = np.mean(best_cost_to_targets)

    jitter = np.mean([abs(vettore_jitter[i] - vettore_jitter[i - 1]) for i in range(1, len(vettore_jitter))])

    return best_node, total_cost_to_optimals, min_cost, best_max_delay, jitter


def calculate_average_and_max_delay(G, start_node, path):
    delays = []
    for target in path:
        if target is not None:
            delay = nx.dijkstra_path_length(G, source=start_node, target=target, weight='weight')
            delays.append(delay)

    avg_delay = round(np.mean(delays), 3) if delays else 0
    max_delay = round(max(delays), 3) if delays else 0

    return avg_delay, max_delay


def crea_grafico(subplot_index, dati, titolo, max_val):
    """
    Parametri:
      - subplot_index: indice del subplot (1, 2, 3, ecc.)
      - dati: vettore di 6 valori; i primi 3 per la Strategia 1 (blu),
              i successivi 3 per la Strategia 2 (rosso)
      - titolo: titolo del grafico
      - max_val: valore massimo dell'asse y (usato in plt.yticks)
    """
    # Numero di categorie (per ciascuna strategia)
    num_categorie = 3
    # Posizioni base per ciascuna categoria (da 0 a num_categorie-1)
    posizioni = np.arange(num_categorie)
    # Larghezza delle barre
    bar_width = 0.35

    # Imposta il subplot corrente
    plt.subplot(1, 3, subplot_index)

    # Crea le barre per la Strategia 1 (blu) e per la Strategia 2 (rosso)
    bars_blue = plt.bar(posizioni - bar_width / 2, dati[:num_categorie],
                        bar_width, color='blue', alpha=0.7, label='Strategia 1')
    bars_red = plt.bar(posizioni + bar_width / 2, dati[num_categorie:],
                       bar_width, color='red', alpha=0.7, label='Strategia 2')

    # Aggiungi i valori sopra ogni barra
    offset = 0.1
    for bar in bars_blue:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + offset,
                 str(round(yval, 2)), ha='center', va='bottom',
                 fontsize=10, fontweight='bold')
    for bar in bars_red:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + offset,
                 str(round(yval, 2)), ha='center', va='bottom',
                 fontsize=10, fontweight='bold')

    # Imposta le etichette dell'asse x per le categorie
    categorie = ["1\nMigrazione", "2\nMigrazioni", "3\nMigrazioni"]
    plt.xticks(posizioni, categorie)

    plt.xlabel("Strategia di Migrazione")
    plt.ylabel("Costo Totale")
    plt.yticks(range(0, max_val))
    plt.grid(axis='y', linestyle='-', alpha=0.7)
    plt.title(titolo)

    # Aggiungi la legenda (in questo caso è gestita direttamente dai label delle barre)
    plt.legend(loc='best')

'''
def main():
    migrazione = []
    media = []
    massimo = []
    jitterino = []
    costo_migrazione_scarico1 = []
    costo_migrazione_scarico2 = []
    costo_migrazione_scarico3 = []
    migration_count1 = []
    migration_count2 = []
    migration_count3 = []
    migration_count4 = []
    migration_count5 = []
    migration_count21 = []
    migration_count22 = []
    migration_count23 = []
    migration_count24 = []
    migration_count25 = []
    migration_count31 = []
    migration_count32 = []
    migration_count33 = []
    migration_count34 = []
    migration_count35 = []
    for n_graph in range(1, 4):
        if n_graph == 1:
            alpha = 3
        elif n_graph == 2:
            alpha = 5.5
        else:
            alpha = 8
        G, positions = plot_mec_graph(alpha)

        # Genera e calcola le distanze per 10 percorsi casuali

        num_iterations = 1
        path_length = 18
        avg_start_to_x = []
        avg_x_to_target = []
        avg_best_max_delay = []

        avg_double_migration_cost = []
        avg_optimal_to_target_double = []
        avg_best_max_delay_double = []

        avg_triple_migration_cost = []
        avg_optimal_to_target_triple = []
        avg_best_max_delay_triple = []

        avg_total_single_migration = []
        avg_total_single_migration_optimal = []
        avg_total_single_migration_target = []

        avg_total_double_migration = []
        avg_total_double_migration_optimal = []
        avg_total_double_migration_target = []

        avg_total_triple_migration = []
        avg_total_triple_migration_optimal = []
        avg_total_triple_migration_target = []
        avg_delay = []
        avg_max_delay = []

        avg_jitter1 = []
        avg_jitter2 = []
        avg_jitter3 = []

        avg_comb_jitter1 = []
        avg_comb_jitter2 = []
        avg_comb_jitter3 = []

        t = 0

        for i in range(num_iterations):
            path = generate_random_path(G, path_length)


            start_node = path[0]  # Nodo iniziale del percorso
            boh, ehh = calculate_average_and_max_delay(G, start_node, path)
            best_node, cost_to_x, min_cost, best_max_delay, jitter1 = best_maximum_single_migration(G, start_node, path)
            best_node_double, cost_to_x_double, min_cost_double, best_max_delay_double, jitter2 = best_maximum_double_migration(
                G,
                start_node,
                path)
            best_node_triple, cost_to_x_triple, min_cost_triple, best_max_delay_triple, jitter3 = best_maximum_triple_migration(
                G,
                start_node,
                path)

            best_note_total, cost_to_x_total, min_cost_total, max_delay_total, comb_jitter1 = best_total_single_migration(G,
                                                                                                            start_node,
                                                                                                            path)
            best_note_total_double, cost_to_x_total_double, min_cost_total_double, max_delay_total_double, comb_jitter2 = best_total_double_migration(
                G, start_node, path)
            best_note_total_triple, cost_to_x_total_triple, min_cost_total_triple, max_delay_total_triple, comb_jitter3 = best_avg_triple_migration(
                G, start_node, path)


            avg_jitter1.append(jitter1)
            avg_jitter2.append(jitter2)
            avg_jitter3.append(jitter3)

            avg_comb_jitter1.append(comb_jitter1)
            avg_comb_jitter2.append(comb_jitter2)
            avg_comb_jitter3.append(comb_jitter3)

            avg_delay.append(boh)
            avg_max_delay.append(ehh)

            avg_start_to_x.append(cost_to_x)
            avg_x_to_target.append(min_cost)
            avg_best_max_delay.append(best_max_delay)

            avg_double_migration_cost.append(cost_to_x_double)
            avg_optimal_to_target_double.append(min_cost_double)
            avg_best_max_delay_double.append(best_max_delay_double)

            avg_triple_migration_cost.append(cost_to_x_triple)
            avg_optimal_to_target_triple.append(min_cost_triple)
            avg_best_max_delay_triple.append(best_max_delay_triple)

            avg_total_single_migration.append(cost_to_x_total)
            avg_total_single_migration_optimal.append(min_cost_total)
            avg_total_single_migration_target.append(max_delay_total)

            avg_total_double_migration.append(cost_to_x_total_double)
            avg_total_double_migration_optimal.append(min_cost_total_double)
            avg_total_double_migration_target.append(max_delay_total_double)

            avg_total_triple_migration.append(cost_to_x_total_triple)
            avg_total_triple_migration_optimal.append(min_cost_total_triple)
            avg_total_triple_migration_target.append(max_delay_total_triple)



        # Calcola la media dei costi da start a X e da X ai nodi target

        print("---------------------------------------------------------------------")
        print(f"Media costo da start a X: {np.mean(avg_start_to_x):.3f}")
        print(f"Media dei costi ai nodi del percorso: {np.mean(avg_x_to_target):.3f}")
        print(f"Media del ritardo massimo: {np.mean(avg_best_max_delay):.3f}")
        print()
        print(f"Media costo totale due migrazioni: {np.mean(avg_double_migration_cost):.3f}")
        print(f"Media dei costi ai nodi del percorso: {np.mean(avg_optimal_to_target_double):.3f}")
        print(f"Media del ritardo massimo: {np.mean(avg_best_max_delay_double):.3f}")
        print()
        print(f"Media costo totale tre migrazioni: {np.mean(avg_triple_migration_cost):.3f}")
        print(f"Media dei costi ai nodi del percorso: {np.mean(avg_optimal_to_target_triple):.3f}")
        print(f"Media del ritardo massimo: {np.mean(avg_best_max_delay_triple):.3f}")
        print("---------------------------------------------------------------------")
        print(f"Media costo singola migrazione ottimizzazione congiunta: {np.mean(avg_total_single_migration):.3f}")
        print(f"Media dei costi ai nodi del percorso: {np.mean(avg_total_single_migration_optimal):.3f}")
        print(f"Media del ritardo massimo: {np.mean(avg_total_single_migration_target):.3f}")
        print()
        print(f"Media costo doppia migrazione ottimizzazione congiunta: {np.mean(avg_total_double_migration):.3f}")
        print(f"Media dei costi ai nodi del percorso: {np.mean(avg_total_double_migration_optimal):.3f}")
        print(f"Media del ritardo massimo: {np.mean(avg_total_double_migration_target):.3f}")
        print()
        print(f"Media costo tripla migrazione ottimizzazione congiunta: {np.mean(avg_total_triple_migration):.3f}")
        print(f"Media dei costi ai nodi del percorso: {np.mean(avg_total_triple_migration_optimal):.3f}")
        print(f"Media del ritardo massimo: {np.mean(avg_total_triple_migration_target):.3f}")
        print("---------------------------------------------------------------------")
        print(f"media ritardo senza migrazione: {np.mean(avg_delay)}")
        print(f"media ritardo massimo senza migrazione: {np.mean(avg_max_delay)}")
        print("---------------------------------------------------------------------")
        print(f"media jitter singola migrazione: {np.mean(avg_jitter1)}")
        print(f"media jitter doppia migrazione: {np.mean(avg_jitter2)}")
        print(f"media jitter tripla migrazione: {np.mean(avg_jitter3)}")
        print("---------------------------------------------------------------------")
        print(f"media jitter congiunta: {np.mean(avg_comb_jitter1)}")
        print(f"media jitter congiunta: {np.mean(avg_comb_jitter2)}")
        print(f"media jitter congiunta: {np.mean(avg_comb_jitter3)}")
        print("---------------------------------------------------------------------")

        migrazione.append(np.mean(avg_start_to_x))
        migrazione.append(np.mean(avg_double_migration_cost))
        migrazione.append(np.mean(avg_triple_migration_cost))
        migrazione.append(np.mean(avg_total_single_migration))
        migrazione.append(np.mean(avg_total_double_migration))
        migrazione.append(np.mean(avg_total_triple_migration))

        media.append(np.mean(avg_x_to_target))
        media.append(np.mean(avg_optimal_to_target_double))
        media.append(np.mean(avg_optimal_to_target_triple))
        media.append(np.mean(avg_total_single_migration_optimal))
        media.append(np.mean(avg_total_double_migration_optimal))
        media.append(np.mean(avg_total_triple_migration_optimal))

        massimo.append(np.mean(avg_best_max_delay))
        massimo.append(np.mean(avg_best_max_delay_double))
        massimo.append(np.mean(avg_best_max_delay_triple))
        massimo.append(np.mean(avg_total_single_migration_target))
        massimo.append(np.mean(avg_total_double_migration_target))
        massimo.append(np.mean(avg_total_triple_migration_target))

        jitterino.append(np.mean(avg_jitter1))
        jitterino.append(np.mean(avg_jitter2))
        jitterino.append(np.mean(avg_jitter3))
        jitterino.append(np.mean(avg_comb_jitter1))
        jitterino.append(np.mean(avg_comb_jitter2))
        jitterino.append(np.mean(avg_comb_jitter3))

        etichette = ["Singola", "Doppia", "Tripla", "Singola\nOpt", "Doppia\nOpt", "Tripla\nOpt"]
        colori = ['royalblue', 'crimson', 'green', 'royalblue', 'crimson', 'green']

        dati1 = [np.mean(avg_start_to_x), np.mean(avg_double_migration_cost), np.mean(avg_triple_migration_cost),
                 np.mean(avg_total_single_migration), np.mean(avg_total_double_migration),
                 np.mean(avg_total_triple_migration)]

        dati2 = [np.mean(avg_x_to_target), np.mean(avg_optimal_to_target_double), np.mean(avg_optimal_to_target_triple),
                 np.mean(avg_total_single_migration_optimal), np.mean(avg_total_double_migration_optimal),
                 np.mean(avg_total_triple_migration_optimal)]

        dati3 = [np.mean(avg_best_max_delay), np.mean(avg_best_max_delay_double), np.mean(avg_best_max_delay_triple),
                 np.mean(avg_total_single_migration_target), np.mean(avg_total_double_migration_target),
                 np.mean(avg_total_triple_migration_target)]

        plt.figure(figsize=(12, 7), dpi=600)
        # Creazione dei tre grafici
        crea_grafico(1, dati1,
                     "Downtime applicazione", 15)

        crea_grafico(2, dati2,
                     "Ritardo medio delle publish", 6)

        crea_grafico(3,
                     dati3,
                     "Ritardo massimo delle publish", 10)
        if n_graph == 1:
            plt.savefig('risultati_congestione_alta.png', dpi=600)
            plt.tight_layout()
        elif n_graph == 2:
            plt.savefig('risultati_congestione_media.png', dpi=600)
            plt.tight_layout()
        else:
            plt.savefig('risultati_congestione_bassa.png', dpi=600)
            plt.tight_layout()



    etichette = ["Singola", "Doppia", "Tripla",
                 "Singola\nOpt", "Doppia\nOpt", "Tripla\nOpt"]
    colori = ['royalblue', 'crimson', 'green', 'royalblue', 'crimson', 'green']

    # Funzione per creare il grafico e aggiungere i valori sopra le barre

    plt.figure(figsize=(12, 7), dpi=600)
    crea_grafico(1, [jitterino[0], jitterino[1], jitterino[2], jitterino[3], jitterino[4], jitterino[5],], "Jitter congestione alta", 4)
    crea_grafico(2, [jitterino[6], jitterino[7], jitterino[8], jitterino[9], jitterino[10], jitterino[11],], "Jitter congestione media", 4)
    crea_grafico(3, [jitterino[12], jitterino[13], jitterino[14], jitterino[15], jitterino[16], jitterino[17],], "Jitter congestione bassa", 4)
    plt.savefig('jitter.png', dpi=600)
    plt.tight_layout()
    plt.show()


    avg_migrazione1 = [migrazione[0], migrazione[6], migrazione[12]]
    avg_migrazione2 = [migrazione[1], migrazione[7], migrazione[13]]
    avg_migrazione3 = [migrazione[2], migrazione[8], migrazione[14]]
    avg_migrazione4 = [migrazione[3], migrazione[9], migrazione[15]]
    avg_migrazione5 = [migrazione[4], migrazione[10], migrazione[16]]
    avg_migrazione6 = [migrazione[5], migrazione[11], migrazione[17]]

    avg_media1 = [media[0], media[6], media[12]]
    avg_media2 = [media[1], media[7], media[13]]
    avg_media3 = [media[2], media[8], media[14]]
    avg_media4 = [media[3], media[9], media[15]]
    avg_media5 = [media[4], media[10], media[16]]
    avg_media6 = [media[5], media[11], media[17]]

    avg_massimo1 = [massimo[0], massimo[6], massimo[12]]
    avg_massimo2 = [massimo[1], massimo[7], massimo[13]]
    avg_massimo3 = [massimo[2], massimo[8], massimo[14]]
    avg_massimo4 = [massimo[3], massimo[9], massimo[15]]
    avg_massimo5 = [massimo[4], massimo[10], massimo[16]]
    avg_massimo6 = [massimo[5], massimo[11], massimo[17]]

    all_migration1 = [np.mean(avg_migrazione1), np.mean(avg_migrazione2), np.mean(avg_migrazione3)]
    all_migration2 = [np.mean(avg_migrazione4), np.mean(avg_migrazione5), np.mean(avg_migrazione6)]

    all_median1 = [np.mean(avg_media1), np.mean(avg_media2), np.mean(avg_media3)]
    all_median2 = [np.mean(avg_media4), np.mean(avg_media5), np.mean(avg_media6)]

    all_max1 = [np.mean(avg_massimo1), np.mean(avg_massimo2), np.mean(avg_massimo3)]
    all_max2 = [np.mean(avg_massimo4), np.mean(avg_massimo5), np.mean(avg_massimo6)]



if __name__ == '__main__':
    main()
'''