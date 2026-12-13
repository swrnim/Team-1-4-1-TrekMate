import math
import requests
import networkx as nx

TIMEOUT = 40
BRouter_URL = "https://brouter.de/brouter"

def haversine_km(a, b):
    """Great-circle distance between (lat, lon) coordinates."""
    lat1, lon1 = a
    lat2, lon2 = b
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * radius * math.asin(math.sqrt(h))


def _networkx_route_metrics(coords):
    """Build a simple graph from returned route geometry and calculate path length."""
    graph = nx.Graph()
    for i in range(len(coords) - 1):
        a = tuple(coords[i])
        b = tuple(coords[i + 1])
        weight = haversine_km((a[1], a[0]), (b[1], b[0]))
        graph.add_edge(a, b, weight=weight)
    if graph.number_of_edges() == 0:
        return 0.0
    start, end = coords[0], coords[-1]
    path = nx.shortest_path(graph, source=tuple(start), target=tuple(end), weight="weight")
    distance = sum(graph[path[i]][path[i+1]]["weight"] for i in range(len(path)-1))
    return distance


def get_trekking_routes(start: dict, destination: dict):
    """
    Request up to three BRouter trekking-profile alternatives using OSM road/path data.
    If BRouter is unavailable, return no route rather than drawing a misleading straight line.
    """
    lonlats = f'{start["lon"]},{start["lat"]}|{destination["lon"]},{destination["lat"]}'
    routes = []
    for alternative in range(3):
        params = {
            "lonlats": lonlats, "profile": "trekking",
            "alternativeidx": alternative, "format": "geojson"
        }
        try:
            response = requests.get(BRouter_URL, params=params, timeout=TIMEOUT)
            if not response.ok:
                continue
            payload = response.json()
            features = payload.get("features", [])
            if not features:
                continue
            geometry = features[0].get("geometry", {})
            coords = geometry.get("coordinates", [])
            if len(coords) < 2:
                continue
            # GeoJSON order is [longitude, latitude].
            distance = _networkx_route_metrics(coords)
            if distance <= 0:
                continue
            routes.append({
                "coordinates": [[float(c[1]), float(c[0])] for c in coords],
                "distance_km": distance,
                "duration_hours": distance / 3.0,  # transparent planning estimate, not a live ETA
                "source": "BRouter trekking profile / OSM"
            })
        except (requests.RequestException, ValueError, KeyError, IndexError, nx.NetworkXException):
            continue
    # Deduplicate alternatives that the routing service may return identically.
    unique = []
    seen = set()
    for route in routes:
        key = round(route["distance_km"], 1)
        if key not in seen:
            unique.append(route)
            seen.add(key)
    return unique
