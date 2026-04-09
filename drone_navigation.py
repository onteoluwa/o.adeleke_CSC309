"""
Assignment 1 - Advanced Drone Delivery Navigation
Implements DFS, BFS, UCS, and A* on the given city graph.
"""

import heapq
from collections import deque

# ── Graph & Heuristic ────────────────────────────────────────────────────────

graph = {
    'A': {'B': 2, 'C': 5, 'D': 1},
    'B': {'A': 2, 'D': 2, 'E': 3},
    'C': {'A': 5, 'D': 2, 'F': 3},
    'D': {'A': 1, 'B': 2, 'C': 2, 'E': 1, 'F': 4},
    'E': {'B': 3, 'D': 1, 'G': 2},
    'F': {'C': 3, 'D': 4, 'G': 1},
    'G': {'E': 2, 'F': 1, 'H': 3},
    'H': {'G': 3}
}

heuristic = {
    'A': 7, 'B': 6, 'C': 6, 'D': 4,
    'E': 2, 'F': 2, 'G': 1, 'H': 0
}

start = 'A'
goal  = 'H'


# ── 1. DFS ───────────────────────────────────────────────────────────────────

def dfs(graph, start, goal):
    """Depth-First Search (no edge costs considered)."""
    stack = [(start, [start])]          # (current_node, path_so_far)
    visited = set()
    nodes_expanded = 0

    while stack:
        node, path = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        nodes_expanded += 1

        if node == goal:
            return path, len(path) - 1, nodes_expanded

        for neighbour in sorted(graph[node].keys(), reverse=True):  # reverse so smallest is popped first
            if neighbour not in visited:
                stack.append((neighbour, path + [neighbour]))

    return None, float('inf'), nodes_expanded


# ── 2. BFS ───────────────────────────────────────────────────────────────────

def bfs(graph, start, goal):
    """Breadth-First Search – finds path with fewest steps."""
    queue = deque([(start, [start])])
    visited = {start}
    nodes_expanded = 0

    while queue:
        node, path = queue.popleft()
        nodes_expanded += 1

        if node == goal:
            return path, len(path) - 1, nodes_expanded

        for neighbour in sorted(graph[node].keys()):
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, path + [neighbour]))

    return None, float('inf'), nodes_expanded


# ── 3. UCS ───────────────────────────────────────────────────────────────────

def ucs(graph, start, goal):
    """Uniform Cost Search – finds path with lowest total edge cost."""
    # heap entries: (cost, node, path)
    heap = [(0, start, [start])]
    visited = {}          # node -> best cost seen
    nodes_expanded = 0

    while heap:
        cost, node, path = heapq.heappop(heap)

        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost
        nodes_expanded += 1

        if node == goal:
            return path, cost, nodes_expanded

        for neighbour, edge_cost in sorted(graph[node].items()):
            new_cost = cost + edge_cost
            if neighbour not in visited or visited[neighbour] > new_cost:
                heapq.heappush(heap, (new_cost, neighbour, path + [neighbour]))

    return None, float('inf'), nodes_expanded


# ── 4. A* ────────────────────────────────────────────────────────────────────

def astar(graph, start, goal, heuristic):
    """A* Search – uses g(n) + h(n) to guide the search."""
    # heap entries: (f, g, node, path)
    heap = [(heuristic[start], 0, start, [start])]
    visited = {}
    nodes_expanded = 0

    while heap:
        f, g, node, path = heapq.heappop(heap)

        if node in visited and visited[node] <= g:
            continue
        visited[node] = g
        nodes_expanded += 1

        if node == goal:
            return path, g, nodes_expanded

        for neighbour, edge_cost in sorted(graph[node].items()):
            new_g = g + edge_cost
            new_f = new_g + heuristic[neighbour]
            if neighbour not in visited or visited[neighbour] > new_g:
                heapq.heappush(heap, (new_f, new_g, neighbour, path + [neighbour]))

    return None, float('inf'), nodes_expanded


# ── 5. OPTIONAL: Battery-constrained UCS ────────────────────────────────────

def ucs_battery(graph, start, goal, max_battery):
    """UCS with a maximum total travel cost (battery limit)."""
    heap = [(0, start, [start])]
    visited = {}
    nodes_expanded = 0

    while heap:
        cost, node, path = heapq.heappop(heap)

        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost
        nodes_expanded += 1

        if node == goal:
            return path, cost, nodes_expanded

        for neighbour, edge_cost in sorted(graph[node].items()):
            new_cost = cost + edge_cost
            if new_cost <= max_battery:          # ← battery constraint
                if neighbour not in visited or visited[neighbour] > new_cost:
                    heapq.heappush(heap, (new_cost, neighbour, path + [neighbour]))

    return None, float('inf'), nodes_expanded


# ── Run & Compare ────────────────────────────────────────────────────────────

def print_result(name, path, metric, nodes_expanded, metric_label="steps"):
    arrow_path = " → ".join(path) if path else "No path found"
    print(f"  Algorithm  : {name}")
    print(f"  Path       : {arrow_path}")
    print(f"  {metric_label:<11}: {metric}")
    print(f"  Nodes expd : {nodes_expanded}")
    print()


if __name__ == "__main__":
    print("=" * 55)
    print("  Drone Delivery Navigation  (A → H)")
    print("=" * 55)
    print()

    dfs_path,  dfs_steps,  dfs_exp  = dfs(graph, start, goal)
    bfs_path,  bfs_steps,  bfs_exp  = bfs(graph, start, goal)
    ucs_path,  ucs_cost,   ucs_exp  = ucs(graph, start, goal)
    ast_path,  ast_cost,   ast_exp  = astar(graph, start, goal, heuristic)

    print_result("DFS",  dfs_path, dfs_steps, dfs_exp,  "Steps     ")
    print_result("BFS",  bfs_path, bfs_steps, bfs_exp,  "Steps     ")
    print_result("UCS",  ucs_path, ucs_cost,  ucs_exp,  "Total cost")
    print_result("A*",   ast_path, ast_cost,  ast_exp,  "Total cost")

    # ── Optional battery demo ──────────────────────────────────────────────
    print("-" * 55)
    print("  Optional: Battery-Constrained Pathfinding")
    print("-" * 55)
    print()
    for battery in (10, 8, 6):
        b_path, b_cost, b_exp = ucs_battery(graph, start, goal, battery)
        label = f"UCS (battery ≤ {battery})"
        print_result(label, b_path if b_path else [], b_cost, b_exp, "Total cost")
