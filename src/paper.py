import random
from statistics import median
import matplotlib.patches as mpatches
import matplotlib.axes as ax
import  Simulazioni
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import matplotlib.colors as mcolors
import time
from matplotlib.lines import Line2D

# Helper function per trovare il miglior server per un segmento dato
# Criterio locale: Minimizza la Latenza Massima (QoS garantita)
def find_best_server_for_segment(G, segment):
    best_node = None
    local_min_max_delay = float('inf')
    segment_latencies = []

    for node in G.nodes:
        # Controllo vincolo risorse
        if G.nodes[node].get('Usage', 0) > 0.7:
            continue

        # Calcola latenze verso tutti i nodi del segmento
        current_latencies = []
        max_delay_for_node = 0
        possible = True

        for target in segment:
            try:
                # Usa weight='weight' come nel tuo codice originale
                dist = nx.dijkstra_path_length(G, source=node, target=target, weight='weight')
                current_latencies.append(dist)
                if dist > max_delay_for_node:
                    max_delay_for_node = dist
            except nx.NetworkXNoPath:
                possible = False
                break

        if possible:
            # Se questo server ha una latenza massima minore del precedente migliore, sceglilo
            if max_delay_for_node < local_min_max_delay:
                local_min_max_delay = max_delay_for_node
                best_node = node
                segment_latencies = current_latencies

    return best_node, segment_latencies

def best_singole_server_placement(G, path):
    timer_start = time.time()
    server, lats = find_best_server_for_segment(G, path)
    timer_end = time.time()
    print(f"Tempo impiegato singolo server: {timer_end - timer_start:.4f} secondi")
    best_config = {
        'split_index': None,  # Indice dove avviene il cambio server
        'server_1': server,  # Server ottimale per la prima parte
        'server_2': None,  # Server ottimale per la seconda parte
        'server_3': None,
        'min_avg_latency': np.mean(lats),  # Criterio principale di scelta (Latenza Media)
        'global_max_latency': max(lats),
        'latencies_list': lats
        , 'jitter': 0
    }
    return best_config


def best_double_server_placement(G, path):
    """
    Trova la suddivisione ottimale del percorso e i due server (Partenza e Migrazione)
    che minimizzano la latenza.

    Logica:
    1. I server vengono scelti minimizzando la Latenza MASSIMA (Minimax) sul loro segmento.
    2. La suddivisione (dove migrare) viene scelta minimizzando la Latenza MEDIA totale.
    """

    best_config = {
        'split_index': None,  # Indice dove avviene il cambio server
        'server_1': None,  # Server ottimale per la prima parte
        'server_2': None,  # Server ottimale per la seconda parte
        'server_3': None,
        'min_avg_latency': float('inf'),  # Criterio principale di scelta (Latenza Media)
        'global_max_latency': float('inf'),
        'latencies_list': [],
        'jitter': 0
    }

    path_len = len(path)

    # --- CICLO PRINCIPALE: Prova tutte le possibili suddivisioni del percorso ---
    # Partiamo da 1 e arriviamo a len-1 per garantire che ci sia almeno un nodo per server
    timer_start = time.time()
    for i in range(1, path_len):
        segment_1 = path[:i]  # Prima parte del percorso
        segment_2 = path[i:]  # Seconda parte del percorso

        # 1. Trova il miglior server per la prima parte
        s1, lats_1 = find_best_server_for_segment(G, segment_1)

        # 2. Trova il miglior server per la seconda parte
        s2, lats_2 = find_best_server_for_segment(G, segment_2)

        # Se per qualche motivo non troviamo server validi (es. tutti pieni o irraggiungibili), saltiamo
        if s1 is None or s2 is None:
            continue

        # 3. Uniamo le latenze per valutare la configurazione globale
        total_latencies = lats_1 + lats_2

        current_avg_latency = np.mean(total_latencies)
        current_max_latency = max(total_latencies)

        # 4. VALUTAZIONE: La logica che hai chiesto.
        # "Se diminuisce la latenza media... va preferito"
        # Quindi usiamo la media come criterio principale di confronto (<)
        if current_avg_latency < best_config['min_avg_latency']:

            # Calcolo Jitter per questa configurazione
            current_jitter = 0
            if len(total_latencies) > 1:
                diffs = [abs(total_latencies[j] - total_latencies[j - 1]) for j in range(1, len(total_latencies))]
                current_jitter = np.mean(diffs)

            best_config.update({
                'split_index': i,
                'server_1': s1,
                'server_2': s2,
                'min_avg_latency': current_avg_latency,
                'global_max_latency': current_max_latency,
                'latencies_list': total_latencies,
                'jitter': current_jitter
            })

    timer_end = time.time()
    print(f"Tempo impiegato 2 server: {timer_end - timer_start:.4f} secondi")
    return best_config

def best_triple_server_placement(G, path):
    best_overall_config = {
        'split_index': (None, None),
        'server_1': None,
        'server_2': None,
        'server_3': None,
        'min_avg_latency': float('inf'),
        'global_max_latency': float('inf'),
        'latencies_list': [],
        'jitter': 0
    }

    path_len = len(path)

    # Ciclo per il primo punto di split (i)
    timer_start = time.time()
    for i in range(1, path_len - 1):
        # Ciclo per il secondo punto di split (j)
        for j in range(i + 1, path_len):
            segments = [
                path[:i],      # Segmento 1
                path[i:j],     # Segmento 2
                path[j:]       # Segmento 3
            ]

            current_servers = []
            current_latencies_combined = []
            possible_config = True

            # Per ogni segmento, trova il miglior server (Minimax)
            for seg in segments:
                s_best, lats_best = find_best_server_for_segment(G, seg)
                if s_best is None:
                    possible_config = False
                    break
                current_servers.append(s_best)
                current_latencies_combined.extend(lats_best)

            if possible_config:
                current_avg = np.mean(current_latencies_combined)

                # Se vuoi aggiungere un "costo" alle migrazioni per evitare split inutili:
                # dist_migr = dist(s1, s2) + dist(s2, s3)
                # current_avg += dist_migr * 0.05

                if current_avg < best_overall_config['min_avg_latency']:
                    best_overall_config.update({
                        'split_index': (i, j),
                        'server_1': current_servers[0],
                        'server_2': current_servers[1],
                        'server_3': current_servers[2],
                        'min_avg_latency': current_avg,
                        'global_max_latency': max(current_latencies_combined),
                        'latencies_list': current_latencies_combined,
                        'jitter': 0
                    })
    timer_end = time.time()
    print(f"Tempo impiegato 3 server: {timer_end - timer_start:.4f} secondi")
    return best_overall_config


import networkx as nx
import numpy as np


def facility_location_migration_with_metrics(G, path, activation_cost):
    """
    Risolve il Facility Location Problem e restituisce i server,
    le assegnazioni e la lista dettagliata delle latenze.
    """
    remaining_nodes = list(path)
    selected_servers = []
    assignments = {}  # {server: [lista_nodi_percorso]}
    latencies_list = []  # Lista piatta di tutte le latenze in ordine di percorso

    # Dizionario per mappare ogni nodo del percorso alla sua latenza finale
    path_latency_map = {node: 0 for node in path}

    timer_start = time.time()
    while remaining_nodes:
        best_server = None
        best_gain = -1
        covered_by_best = []
        temp_latencies = {}

        # 1. Valutazione dei server candidati (Usage <= 0.7)
        for s_cand in G.nodes:
            if G.nodes[s_cand].get('Usage', 0) > 0.7:
                continue

            current_covered = []
            current_gain_sum = 0
            current_temp_latencies = {}

            for p_node in remaining_nodes:
                # Calcoliamo la latenza reale sul grafo
                dist = nx.dijkstra_path_length(G, s_cand, p_node, weight='weight')

                # Definiamo un "guadagno" rispetto a una soglia di QoS (es. 10ms)
                # Se la latenza è bassa, il guadagno è alto
                threshold = 10
                if dist < threshold:
                    current_covered.append(p_node)
                    current_gain_sum += (threshold - dist)
                    current_temp_latencies[p_node] = dist

            # Profitto = Beneficio di latenza - Costo fisso di attivazione/migrazione
            profit = current_gain_sum - activation_cost

            if profit > best_gain:
                best_gain = profit
                best_server = s_cand
                covered_by_best = current_covered
                temp_latencies = current_temp_latencies

        # Se non ci sono più server vantaggiosi, assegniamo i restanti al server più vicino
        if best_server is None or not covered_by_best:
            if remaining_nodes:
                # Fallback: per i nodi rimasti, cerca il server più vicino in assoluto
                for p_node in remaining_nodes:
                    # (Logica di emergenza per non lasciare nodi scoperti)
                    best_s_fallback = min(
                        [n for n in G.nodes if G.nodes[n].get('Usage', 0) <= 0.7],
                        key=lambda s: nx.dijkstra_path_length(G, s, p_node, weight='weight')
                    )
                    dist = nx.dijkstra_path_length(G, best_s_fallback, p_node, weight='weight')
                    selected_servers.append(best_s_fallback)
                    path_latency_map[p_node] = dist
                break
            break

        selected_servers.append(best_server)
        assignments[best_server] = covered_by_best
        for n in covered_by_best:
            path_latency_map[n] = temp_latencies[n]
            remaining_nodes.remove(n)

    timer_end = time.time()
    print(f"Tempo impiegato FLM: {timer_end - timer_start:.4f} secondi")

    # Ordiniamo la lista delle latenze seguendo l'ordine cronologico del percorso
    ordered_latencies = [path_latency_map[node] for node in path]

    # Calcolo Jitter (differenza media tra latenze consecutive)
    jitter = np.mean([abs(ordered_latencies[i] - ordered_latencies[i - 1])
                      for i in range(1, len(ordered_latencies))]) if len(ordered_latencies) > 1 else 0

    return {
        'servers': list(dict.fromkeys(selected_servers)),  # Rimuove duplicati mantenendo l'ordine
        'assignments': assignments,
        'latencies_list': ordered_latencies,
        'avg_latency': np.mean(ordered_latencies),
        'max_latency': max(ordered_latencies),
        'jitter': jitter
    }


def optimal_migration_dp(G, path, activation_cost):
    n = len(path)
    table = [float('inf')] * (n + 1)
    table[0] = 0
    best_split = [0] * (n + 1)
    segment_info = {}

    timer_start = time.time()

    # Pre-calcolo delle matrici delle distanze (Ottimizzazione SDN implicita)
    # nx.all_pairs_dijkstra_path_length è pesante, lo facciamo una volta.
    # In un vero Controller SDN, questo dato è già presente in RAM.
    print("Pre-calcolo matrice distanze (Simulazione Knowledge Base SDN)...")
    dist_matrix = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))

    # 1. PRE-CALCOLO Segmenti
    for i in range(n):
        for j in range(i + 1, n + 1):
            segment = path[i:j]
            best_s = None
            min_max_lat = float('inf')
            best_lats = []

            for s_cand in G.nodes:
                if G.nodes[s_cand].get('Usage', 0) > 0.7:
                    continue

                # Uso della matrice delle distanze (Lookup O(1)) invece di Dijkstra O(E+VlogV)
                current_lats = [dist_matrix[s_cand][p_node] for p_node in segment]
                max_lat = max(current_lats)

                if max_lat < min_max_lat:
                    min_max_lat = max_lat
                    best_s = s_cand
                    best_lats = current_lats

            segment_info[(i, j)] = {
                'server': best_s,
                'cost': sum(best_lats),
                'lats': best_lats
            }

    # 2. CORE DP
    for j in range(1, n + 1):
        for i in range(j):
            current_mig_cost = activation_cost if i > 0 else 0
            total_cost = table[i] + segment_info[(i, j)]['cost'] + current_mig_cost

            if total_cost < table[j]:
                table[j] = total_cost
                best_split[j] = i

    # 3. RICOSTRUZIONE (Modificata per estrarre i punti di split)
    final_servers = []
    final_latencies = []
    optimal_splits = []  # MODIFICA: Nuova lista per memorizzare gli indici di split

    curr = n
    optimal_splits.append(n)  # L'ultimo split è la fine del percorso

    while curr > 0:
        prev = best_split[curr]
        info = segment_info[(prev, curr)]
        final_servers.append(info['server'])
        final_latencies = info['lats'] + final_latencies

        optimal_splits.append(prev)  # MODIFICA: Memorizziamo l'indice di split precedente
        curr = prev

    final_servers.reverse()
    optimal_splits.reverse()  # MODIFICA: Ordiniamo gli indici da 0 a N

    timer_end = time.time()
    print(f"Tempo impiegato DP: {timer_end - timer_start:.4f} secondi")

    # MODIFICA: Ritorno del dizionario aggiornato con 'splits'
    return {
        'servers': final_servers,
        'splits': optimal_splits,  # Es: [0, 7, 18] -> S1 copre path[0:7], S2 copre path[7:18]
        'latencies_list': final_latencies,
        'avg_latency': np.mean(final_latencies),
        'max_latency': max(final_latencies),
        'total_cost': table[n],
        'num_migrations': len(final_servers) - 1
    }

def plot_optimization_results(G, path, best_config):
    pos = nx.spring_layout(G, seed=42)  # Posizionamento dei nodi
    plt.figure(figsize=(12, 8))

    # --- 1. PREPARAZIONE COLORI NODI ---
    node_colors = []
    for node in G.nodes:
        usage = G.nodes[node].get('Usage', 0)

        if node == best_config['server_1'] or node == best_config['server_2'] or node == best_config['server_3']:
            node_colors.append('yellow')  # Colore speciale per i server scelti
        elif usage > 0.7:
            # Gradiente Rosso per nodi occupati (più è alto usage, più è acceso)
            node_colors.append(plt.cm.Reds(usage))
        else:
            # Gradiente Verde per nodi liberi (più è basso usage, più è scuro/saturo)
            node_colors.append(plt.cm.Greens(usage + 0.3))

    # --- 2. DISEGNO GRAFO BASE ---
    # Disegniamo tutti i nodi e gli archi standard
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500, alpha=0.9, edgecolors='black')
    nx.draw_networkx_edges(G, pos, edge_color='lightgray', alpha=0.5)
    nx.draw_networkx_labels(G, pos, font_size=10, font_color='black')

    # --- 3. EVIDENZIARE I SERVER SCELTI (Bordi più spessi) ---
    if best_config['server_3'] :
        chosen_servers = [best_config['server_1'], best_config['server_2'], best_config['server_3']]
    elif best_config['server_2'] :
        chosen_servers = [best_config['server_1'], best_config['server_2']]
    else:
        chosen_servers = [best_config['server_1']]
    nx.draw_networkx_nodes(G, pos, nodelist=chosen_servers, node_color='yellow',
                           node_size=800, edgecolors='orange', linewidths=3)

    # --- 4. EVIDENZIARE IL PERCORSO (Archi Rossi) ---
    path_edges = list(zip(path, path[1:]))
    nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color='red', width=3, label='Percorso Veicolo')

    # --- 5. EVIDENZIARE I NODI DEL PERCORSO ---
    nx.draw_networkx_nodes(G, pos, nodelist=path, node_shape='s', node_size=200,
                           node_color='none', linewidths=2)

    # Legenda e Titolo
    plt.title(f"Ottimizzazione Migrazione: Split al nodo {best_config['split_index']}\n"
              f"Verde: Liberi | Rosso: Occupati | Giallo: Server Scelti | Blu (Quadrati): Percorso")

    # Mock legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Server Selezionato', markerfacecolor='yellow', markersize=10),
        Line2D([0], [0], color='red', lw=3, label='Percorso Veicolo'),
    ]
    plt.legend(handles=legend_elements, loc='upper right')

    plt.axis('off')
    plt.show()


def plot_optimization_results_dp(G, path, dp_results):
    pos = nx.spring_layout(G, seed=42)  # Posizionamento dei nodi
    plt.figure(figsize=(12, 8))

    # --- ADATTAMENTO: Leggiamo l'output dinamico della DP ---
    servers_chosen = dp_results['servers']
    splits = dp_results['splits']

    # --- 1. PREPARAZIONE COLORI NODI ---
    node_colors = []
    for node in G.nodes:
        usage = G.nodes[node].get('Usage', 0)

        if node in servers_chosen:
            node_colors.append('yellow')  # Colore speciale per i server scelti
        elif usage > 0.7:
            # Gradiente Rosso per nodi occupati
            node_colors.append(plt.cm.Reds(usage))
        else:
            # Gradiente Verde per nodi liberi
            node_colors.append(plt.cm.Greens(usage + 0.3))

    # --- 2. DISEGNO GRAFO BASE ---
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500, alpha=0.9, edgecolors='black')
    nx.draw_networkx_edges(G, pos, edge_color='lightgray', alpha=0.5)
    nx.draw_networkx_labels(G, pos, font_size=10, font_color='black')

    # --- 3. EVIDENZIARE I SERVER SCELTI (Bordi più spessi) ---
    nx.draw_networkx_nodes(G, pos, nodelist=servers_chosen, node_color='yellow',
                           node_size=800, edgecolors='orange', linewidths=3)

    # --- 4. EVIDENZIARE IL PERCORSO (Archi Rossi) ---
    path_edges = list(zip(path, path[1:]))
    nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color='red', width=3)

    # --- 5. EVIDENZIARE I NODI DEL PERCORSO (Quadrati Blu) ---
    # Nota: ho aggiunto edgecolors='blue' perché in node_color='none' altrimenti non si vedono
    nx.draw_networkx_nodes(G, pos, nodelist=path, node_shape='s', node_size=200,
                           node_color='none', linewidths=2)

    # --- 6. NUOVO: ARCHI TRATTEGGIATI (SERVER -> NODI SERVITI) ---
    for i, server in enumerate(servers_chosen):
        start_idx = splits[i]
        end_idx = splits[i + 1]
        segment_nodes = path[start_idx:end_idx]

        for client_node in segment_nodes:
            if server == client_node:
                continue  # Evitiamo di disegnare un trattino da un nodo a se stesso

            x_coords = [pos[server][0], pos[client_node][0]]
            y_coords = [pos[server][1], pos[client_node][1]]

            # Linea tratteggiata arancione per mostrare l'assegnazione
            plt.plot(x_coords, y_coords, color='blue', linestyle='--', linewidth=1.5, alpha=0.8)

    # --- Legenda e Titolo ---
    # Estraiamo i nodi in cui è avvenuto lo split (escludendo l'inizio e la fine)
    split_nodes = [str(path[s]) for s in splits[1:-1]] if len(splits) > 2 else ["Nessuno"]
    split_str = ", ".join(split_nodes)

    plt.title(f"Ottimizzazione DP: Split ai nodi [{split_str}]\n"
              f"Verde: Liberi | Rosso: Occupati | Giallo: Server Scelti ")

    # Mock legend aggiornata
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Server Selezionato', markerfacecolor='yellow',
               markeredgecolor='orange', markersize=10),
        Line2D([0], [0], color='red', lw=3, label='Percorso Veicolo'),
        Line2D([0], [0], color='blue', lw=1.5, linestyle='--', label='Assegnazione Server-Nodo'),
    ]
    plt.legend(handles=legend_elements, loc='upper right')

    plt.axis('off')
    plt.tight_layout()
    plt.show()


def main():
    latency_single_migration = []
    max_latency_single_migration = []
    latency_no_migration = []
    max_latency_no_migration = []
    latency_double_migration = []
    max_latency_double_migration = []
    FLM_latency = []
    FLM_max_latency = []
    dp_latency = []
    dp_max_latency = []
    for i in range(1):
        G, positions = Simulazioni.plot_mec_graph(8)
        path = Simulazioni.generate_random_path(G, 18)

        best_config = best_singole_server_placement(G, path)
        latency_no_migration.append(best_config['min_avg_latency'])
        max_latency_no_migration.append(best_config['global_max_latency'])
        plot_optimization_results(G, path, best_config)


        best_config = best_double_server_placement(G, path)
        latency_single_migration.append(best_config['min_avg_latency'])
        max_latency_single_migration.append(best_config['global_max_latency'])
        plot_optimization_results(G, path, best_config)



        best_config = best_triple_server_placement(G, path)
        latency_double_migration.append(best_config['min_avg_latency'])
        max_latency_double_migration.append(best_config['global_max_latency'])
        # plot_optimization_results(G, path, best_config)


        best_config = facility_location_migration_with_metrics(G, path, 1)
        FLM_latency.append(best_config['avg_latency'])
        FLM_max_latency.append(best_config['max_latency'])

        best_config = optimal_migration_dp(G, path, 5)
        dp_latency.append(best_config['avg_latency'])
        dp_max_latency.append(best_config['max_latency'])


        plot_optimization_results_dp(G, path, best_config)


    print('singolo server', np.mean(latency_no_migration), np.mean(max_latency_no_migration))
    print('double server', np.mean(latency_single_migration), np.mean(max_latency_single_migration))
    print('triple server', np.mean(latency_double_migration), np.mean(max_latency_double_migration))
    print('FLM', np.mean(FLM_latency), np.mean(FLM_max_latency))
    print('DP', np.mean(dp_latency), np.mean(dp_max_latency))

if __name__ == '__main__':
    main()
