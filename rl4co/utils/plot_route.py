import matplotlib.pyplot as plt

def plot_route(coords, route, title="EVRP Route"):
    path = coords[route]

    plt.figure(figsize=(6, 6))
    plt.plot(path[:, 0], path[:, 1], '-o', linewidth=2)

    # depot
    plt.scatter(coords[0, 0], coords[0, 1], c='red', s=120, label='Depot')

    # customers + stations
    plt.scatter(coords[1:, 0], coords[1:, 1], c='blue', s=40, label='Nodes')

    plt.legend()
    plt.title(title)
    plt.grid(True)
    plt.show()
