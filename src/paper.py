import Simulazioni
import time
import seaborn as sns
import pandas as pd
import random
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    'font.family': 'sans-serif', # O 'sans-serif' se preferisci
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.5,
    'lines.linewidth': 2.0,
    'savefig.dpi': 300 # Qualità per la sottomissione
})

# Imposta attributo 'Usage' di tutti i server a 'base_load'
def reset_network_load(graph, base_load=0.1):
    for node in graph.nodes:
        graph.nodes[node]['Usage'] = base_load


# Modifica il'attributi 'weight' con il parametro p
def weight_adjust(graph, p):
    for u, v in graph.edges():
        # Ricalcola il peso con il nuovo p
        new_weight = Simulazioni.calculate_edge_weight(p)
        graph[u][v]['weight'] = new_weight


# Aggiorna attributo 'Usage' di un singolo server incrementandolo di 'footprint'
def usage_adjust(graph, server_to_adjust, footprint):
    current_usage = graph.nodes[server_to_adjust].get('Usage', 0)
    graph.nodes[server_to_adjust]['Usage'] = min(current_usage + footprint, 0.99)


def calculate_jains_index(server_usages):

    usages = np.array(server_usages)
    n = len(usages)

    # Se i server sono tutti a 0 (rete vuota), il bilanciamento è "perfetto"
    if np.sum(usages) == 0:
        return 1.0

    numerator = np.sum(usages) ** 2
    denominator = n * np.sum(usages ** 2)

    return numerator / denominator


def facility_location_migration_with_metrics(graph, path, activation_cost):
    """
    Risolve il Facility Location Problem e restituisce i server,
    le assegnazioni e la lista dettagliata delle latenze.
    """
    remaining_nodes = list(path)
    selected_servers = []
    assignments = {}  # {server: [lista_nodi_percorso]}

    # Dizionario per mappare ogni nodo del percorso alla sua latenza finale
    path_latency_map = {node: 0 for node in path}

    timer_start = time.time()
    while remaining_nodes:
        best_server = None
        best_gain = -1
        covered_by_best = []
        temp_latencies = {}

        # 1. Valutazione dei server candidati (Usage <= 0.7)
        for s_cand in graph.nodes:
            if graph.nodes[s_cand].get('Usage', 0) > 0.7:
                continue

            current_covered = []
            current_gain_sum = 0
            current_temp_latencies = {}

            for p_node in remaining_nodes:
                # Calcoliamo la latenza reale sul grafo
                dist = nx.dijkstra_path_length(graph, s_cand, p_node, weight='weight')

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
                        [n for n in graph.nodes if graph.nodes[n].get('Usage', 0) <= 0.7],
                        key=lambda s: nx.dijkstra_path_length(graph, s, p_node, weight='weight')
                    )
                    dist = nx.dijkstra_path_length(graph, best_s_fallback, p_node, weight='weight')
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


def optimal_migration_dp(graph, path):
    n = len(path)
    table = [float('inf')] * (n + 1)
    table[0] = 0
    best_split = [0] * (n + 1)
    segment_info = {}

    # Parametri (Sarebbe ideale passarli come argomenti della funzione in futuro)
    latency_weight = 3.0
    migration_weight = 2.0
    fixed_migration_weight = 7.0
    d_proc = 0.15  # Elaborazione hardware base (ms)

    timer_start = time.time()

    # Pre-calcolo delle distanze.
    # NOTA: Assicurati che 'weight' sia l'attributo giusto (se hai usato 'latency' per gli archi, cambialo qui!)
    dist_matrix = dict(nx.all_pairs_dijkstra_path_length(graph, weight='weight'))

    # 1. PRE-CALCOLO Segmenti (Ora include il carico del server per OGNI frame)
    for i in range(n):
        for j in range(i + 1, n + 1):
            segment = path[i:j]
            best_s = None
            min_segment_cost = float('inf')
            best_lats = []

            for s_cand in graph.nodes:
                usage = graph.nodes[s_cand].get('Usage', 0)
                if usage > 0.95:  # Scarta i server saturi
                    continue

                # 1. Calcolo latenza di PROCESSAMENTO (Modello a coda M/M/1)
                # Si applica sempre, in base a quanto è carico il server ora
                proc_lat = d_proc / (1 - min(usage, 0.99))

                # 2. Calcolo latenza END-TO-END (Rete + Processamento) per ogni nodo del segmento
                # Questo garantisce che i grafici finali mostrino l'aumento reale!
                current_lats = [dist_matrix[p_node][s_cand] + proc_lat for p_node in segment]

                # Il costo del segmento è la somma delle latenze che subirà il veicolo
                segment_cost = sum(current_lats)

                if segment_cost < min_segment_cost:
                    min_segment_cost = segment_cost
                    best_s = s_cand
                    best_lats = current_lats

            segment_info[(i, j)] = {
                'server': best_s,
                'cost': min_segment_cost,
                'lats': best_lats
            }

    # 2. CORE DP (Ora gestisce solo i costi di attivazione/migrazione di rete)
    for j in range(1, n + 1):
        for i in range(j):
            current_mig_cost = 0

            if i > 0:
                prev_split = best_split[i]
                server_precedente = segment_info[(prev_split, i)]['server']
                server_attuale = segment_info[(i, j)]['server']

                if server_precedente != server_attuale:
                    # Costo di migrazione: Trasferimento dati sulla rete + Penale fissa
                    net_distance = dist_matrix[server_precedente][server_attuale]
                    current_mig_cost = (net_distance * migration_weight) + fixed_migration_weight

            weighted_segment_cost = segment_info[(i, j)]['cost'] * latency_weight
            total_cost = table[i] + weighted_segment_cost + current_mig_cost

            if total_cost < table[j]:
                table[j] = total_cost
                best_split[j] = i

    # 3. RICOSTRUZIONE
    final_servers = []
    final_latencies = []
    optimal_splits = [n]

    curr = n
    while curr > 0:
        prev = best_split[curr]
        info = segment_info[(prev, curr)]
        final_servers.append(info['server'])
        final_latencies = info['lats'] + final_latencies
        optimal_splits.append(prev)
        curr = prev

    final_servers.reverse()
    optimal_splits.reverse()

    total_migration_time = 0

    # Calcoliamo il tempo solo se ci sono almeno DUE server diversi nella lista dei salti
    if len(final_servers) > 1:
        for i in range(len(final_servers) - 1):
            s_partenza = final_servers[i]
            s_arrivo = final_servers[i + 1]
            distanza_rete = dist_matrix[s_partenza][s_arrivo]
            # Tempo = (Distanza * Peso) + Overhead Fisso
            total_migration_time += (distanza_rete * migration_weight)
    else:
        # Caso: 1 solo server scelto (nessuna migrazione)
        total_migration_time = 0

    timer_end = time.time()

    return {
        'servers': final_servers,
        'splits': optimal_splits,
        'latencies_list': final_latencies,
        'avg_latency': np.mean(final_latencies) if final_latencies else 0,  # Protezione divisione per zero
        'max_latency': max(final_latencies) if final_latencies else 0,
        'total_cost': table[n],
        'num_migrations': len(final_servers) - 1,
        'total_downtime': total_migration_time
    }


def plot_optimization_results_dp(pos, graph, path, dp_results):

    plt.figure(figsize=(12, 8))

    # --- ADATTAMENTO: Leggiamo risultato dinamico della DP ---
    servers_chosen = dp_results['servers']
    splits = dp_results['splits']

    # --- 1. PREPARAZIONE COLORI NODI ---
    node_colors = []
    for node in graph.nodes:
        usage = graph.nodes[node].get('Usage', 0)

        if node in servers_chosen:
            node_colors.append('yellow')  # Colore speciale per i server scelti
        elif usage > 0.95:
            # Gradiente Rosso per nodi occupati
            node_colors.append(plt.cm.Reds(usage))
        else:
            # Gradiente Verde per nodi liberi
            node_colors.append(plt.cm.Greens(usage + 0.3))

    # --- 2. DISEGNO GRAFO BASE ---
    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=500, alpha=0.9, edgecolors='black')
    nx.draw_networkx_edges(graph, pos, edge_color='lightgray', alpha=0.5)
    nx.draw_networkx_labels(graph, pos, font_size=10, font_color='black')

    # --- 3. EVIDENZIARE I SERVER SCELTI (Bordi più spessi) ---
    nx.draw_networkx_nodes(graph, pos, nodelist=servers_chosen, node_color='yellow',
                           node_size=800, edgecolors='orange', linewidths=3)

    # --- 4. EVIDENZIARE IL PERCORSO (Archi Rossi) ---
    path_edges = list(zip(path, path[1:]))
    nx.draw_networkx_edges(graph, pos, edgelist=path_edges, edge_color='red', width=3)

    # --- 5. EVIDENZIARE I NODI DEL PERCORSO (Quadrati Blu) ---
    # Nota: ho aggiunto edgecolors='blue' perché in node_color='none' altrimenti non si vedono
    nx.draw_networkx_nodes(graph, pos, nodelist=path, node_shape='s', node_size=200,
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


def plot_latency_violin_updated(latenze_08, latenze_06):
    if not latenze_08 or not latenze_06:
        raise ValueError("Both datasets must contain latency values.")

    data = pd.DataFrame({
        'Latency (ms)': latenze_08 + latenze_06,
        'Scenario': (
            ['p=0.8 (Stable)'] * len(latenze_08) +
            ['p=0.6 (Degraded)'] * len(latenze_06)
        )
    })

    order = ['p=0.8 (Stable)', 'p=0.6 (Degraded)']
    palette = {
        'p=0.8 (Stable)': '#2ecc71',
        'p=0.6 (Degraded)': '#e67e22'
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.violinplot(
        data=data,
        x='Scenario',
        y='Latency (ms)',
        hue='Scenario',
        order=order,
        palette=palette,
        inner='quartile',
        cut=0,
        linewidth=1,
        ax=ax
    )

    mean_08 = float(np.mean(latenze_08))
    mean_06 = float(np.mean(latenze_06))

    ax.axhline(mean_08, color=palette['p=0.8 (Stable)'], linestyle='--', alpha=0.8, linewidth=1.5)
    ax.axhline(mean_06, color=palette['p=0.6 (Degraded)'], linestyle='--', alpha=0.8, linewidth=1.5)

    ax.set_title('Statistical Distribution of Latency: p=0.8 vs p=0.6 Scenarios', fontsize=14)
    ax.set_xlabel('Network Scenario')
    ax.set_ylabel('End-to-End Latency (ms)')
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    # Clean manual legend
    handles = [
        Line2D([0], [0], color=palette['p=0.8 (Stable)'], linestyle='--', linewidth=1.5, label=f'Mean p=0.8: {mean_08:.2f} ms'),
        Line2D([0], [0], color=palette['p=0.6 (Degraded)'], linestyle='--', linewidth=1.5, label=f'Mean p=0.6: {mean_06:.2f} ms')
    ]
    ax.legend(handles=handles, loc='upper left', frameon=True)

    fig.tight_layout()
    plt.show()


def plot_scalability_results(stats_scalabilita):
    # 1. Data extraction
    utenti = [s['n_utenti'] for s in stats_scalabilita]
    avg_lats = [s['avg_lat'] for s in stats_scalabilita]
    max_lats = [s['max_lat'] for s in stats_scalabilita]
    jitter = [s['jitter'] for s in stats_scalabilita]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # --- Y1 AXIS: Timing Metrics (Latency and Jitter) ---

    ax1.set_xlabel('Number of Vehicles in the System (Network Load)', fontweight='bold')
    ax1.set_ylabel('Time (ms)', color='black', fontweight='bold')

    # Plot latency and jitter on the same Y axis
    line2 = ax1.plot(utenti, max_lats, color='tab:blue', label='Maximum Latency', linestyle='-')
    line1 = ax1.plot(utenti, avg_lats, color='tab:green', label='Average Latency')
    line3 = ax1.plot(utenti, jitter, color='tab:red', label='Jitter', linestyle='--')

    ax1.set_ylabel('Time (ms)')  # Single label for time-based metrics

    ax1.tick_params(axis='y', labelcolor='black')
    ax1.grid(True, linestyle='-', alpha=0.6)

    # --- Title and Unified Legend ---
    plt.title('Scalability Analysis: Average Latency, Maximum Latency, and Jitter', fontsize=14, pad=15)

    # Combine legends from axes into a single box
    lns = line1 + line2 + line3
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper left', framealpha=0.9)

    fig.tight_layout()
    plt.show()


def plot_downtime(stats_scalabilita):
    # Data extraction from the list of dictionaries
    veicoli = [s['n_utenti'] for s in stats_scalabilita]
    downtime = [s['total_downtime'] for s in stats_scalabilita]
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # --- AXIS 1: Migration Delay ---
    color = 'tab:red'
    ax1.set_xlabel('Number of Vehicles in the System')
    ax1.set_ylabel('Time (ms)', color=color, fontweight='bold')

    # "Migration Delay" is more professional for academic papers
    line1 = ax1.plot(veicoli, downtime, color=color, label='Migration Delay', linewidth=2)

    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='-', alpha=0.6)

    # --- Title and Legend ---
    plt.title('Migration Delay Analysis', fontsize=14)

    # Combine legends
    lns = line1
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper left')

    fig.tight_layout()
    plt.show()


def plot_jains_index_comparison(stats_scalabilita):
    veicoli = [s['n_utenti'] for s in stats_scalabilita]
    jains_index = [calculate_jains_index(s['all_usages']) for s in stats_scalabilita]
    max_jains_index = [s['cumulative_max_latency'] for s in stats_scalabilita]
    plt.figure(figsize=(8, 5))

    # Linea della tua soluzione (blu, continua, pallini)
    plt.plot(veicoli, jains_index, label="Network-Aware DP (Proposed)",
             color='#1f77b4', linestyle='-', linewidth=2)

    # Linea del baseline (rossa, tratteggiata, x)
    plt.plot(veicoli, max_jains_index, label="Shortest Path DP (Baseline)",
             color='#d62728', linestyle='-', linewidth=2)

    plt.title("MEC Server Load Balancing")
    plt.xlabel('Number of Vehicles in the System')
    plt.ylabel("Jain's Fairness Index")

    # Fissiamo l'asse Y da 0 a 1.1 per far vedere bene che 1.0 è il massimo
    plt.ylim(0, 1.1)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower left')  # O 'best'
    plt.tight_layout()

    # Salva il grafico in alta qualità per il paper
    plt.show()


def main():
    num_veicoli = 500
    min_len = 18
    max_len = 18
    avg_len = []
    footprint = 0.03
    stats_scalabilita = []

    FLM_latency08 = []
    FLM_max_latency08 = []
    dp_latency08 = []
    dp_max_latency08 = []

    FLM_latency06 = []
    FLM_max_latency06 = []
    dp_latency06 = []
    dp_max_latency06 = []

    latenze_totali08=[]
    splits08=[]
    latenze_totali06=[]
    splits06=[]

    total_migration = []
    current_max_latency = []
    cumulative_max_latency = []

    graph, positions = Simulazioni.plot_mec_graph(8, 0.8)

    for i in range(num_veicoli):
        target_length = random.randint(min_len, max_len)
        avg_len.append(target_length)
        path = Simulazioni.generate_random_path(graph, target_length)

        best_config = optimal_migration_dp(graph, path)
        dp_latency08.append(best_config['avg_latency'])
        dp_max_latency08.append(best_config['max_latency'])
        latenze_totali08.extend(best_config['latencies_list'])
        splits08.append(best_config['splits'])

        all_usages = [graph.nodes[node].get('Usage', 0) for node in graph.nodes]
        avg_usage = np.mean(all_usages)
        std_usage = np.std(all_usages)

        lista_latenze = best_config['latencies_list']
        if len(lista_latenze) > 1:
            # Calcola la differenza tra latenze consecutive, ne prende l'assoluto e fa la media
            jitter_veicolo = np.mean(np.abs(np.diff(lista_latenze)))
        else:
            jitter_veicolo = 0



        current_max_latency.append(best_config['max_latency'])
        values = calculate_jains_index(current_max_latency)

        stats_scalabilita.append({
            'n_utenti': i,
            'avg_lat': best_config['avg_latency'],
            'max_lat': best_config['max_latency'],
            'jitter': jitter_veicolo,
            'num_mig': best_config['num_migrations'],
            'all_usages': all_usages,
            'avg_usage': avg_usage,
            'std_usage': std_usage,
            'total_downtime': best_config['total_downtime'],
            'cumulative_max_latency': values
        })

        splits = best_config['splits']
        server_scelti = best_config['servers']
        total_migration.append(best_config['num_migrations'])

        # 4. AGGIORNAMENTO CARICO: Scegli un server usato e "sporcalo"
        # Scegliamo un server a caso tra quelli che la DP ha appena selezionato
        server_da_occupare = random.choice(server_scelti)
        nodi_serviti = [path[i] for i, s in enumerate(splits) if s == server_da_occupare]

        usage_adjust(graph, server_da_occupare, footprint)  # Aumenta 'Usage' del server scelto

        if i % 100 == 0:
            print(f"Veicolo {i+1} di {num_veicoli} completato")
            plot_optimization_results_dp(positions, graph, path, best_config)

        if stats_scalabilita[-1]['avg_usage'] > 0.94:
            print(f"Attenzione: rete congestionata (Avg Usage: {stats_scalabilita[-1]['avg_usage']:.2f}, numero veicoli: {i+1}, lunghezza media percorso: {np.mean(avg_len):.2f}).")
            break

        '''
        best_config = facility_location_migration_with_metrics(G, path, 1)
        FLM_latency06.append(best_config['avg_latency'])
        FLM_max_latency06.append(best_config['max_latency'])
        '''

        best_config = optimal_migration_dp(graph, path)
        dp_latency06.append(best_config['avg_latency'])
        dp_max_latency06.append(best_config['max_latency'])
        latenze_totali06.extend(best_config['latencies_list'])
        splits06.append(best_config['splits'])
        # plot_optimization_results_dp(G, path, best_config, positions)

    plot_latency_violin_updated(latenze_totali08, latenze_totali06)
    plot_scalability_results(stats_scalabilita)
    plot_downtime(stats_scalabilita)
    plot_jains_index_comparison(stats_scalabilita)
    print("media num migrazioni", np.mean(total_migration))

    # print('FLM p=0.8', np.mean(FLM_latency08), np.mean(FLM_max_latency08), 'FLM p=0.6', np.mean(FLM_latency06), np.mean(FLM_max_latency06),)
    # print('DP p=0.8', np.mean(dp_latency08), np.mean(dp_max_latency08), 'DP p=0.6', np.mean(dp_latency06), np.mean(dp_max_latency06),)

if __name__ == '__main__':
    main()
