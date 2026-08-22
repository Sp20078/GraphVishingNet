# GraphVishingNet — Graph Schema

## Overview

The telecom knowledge graph is a **heterogeneous graph** with 6 node types and 4 edge types.
Each node type represents a telecom entity; edges represent relationships between them.

---

## Node Types

| Node Type   | ID Field       | Key Attributes                          | Description                        |
|-------------|----------------|-----------------------------------------|------------------------------------|
| `Phone`     | `phone_id`     | `msisdn`, `is_phishing`                | Phone numbers (MSISDN)             |
| `Subscriber`| `subscriber_id`| `name`, `age`, `account_age_months`    | Account holders (synthetic)        |
| `Device`    | `device_id`    | `imei`, `model`, `is_phishing`         | Mobile devices (IMEI)              |
| `IP`        | `ip_id`        | `address`, `is_vpn`, `is_phishing`     | IP addresses                       |
| `URL`       | `url_id`       | `url`, `domain`, `is_phishing`         | Web URLs                           |
| `Call`      | `call_id`      | `day`, `hour`, `duration_sec`,         | Individual call records            |
|             |                | `is_phishing`, `campaign_id`           |                                    |

### Node Counts (from synthetic data)

- Phone: ~4,000
- Subscriber: ~2,000
- Device: ~1,500
- IP: ~800
- URL: ~300
- Call: ~815,000

---

## Edge Types

| Edge Type       | Source Node | Target Node | Key Attributes  | Description                      |
|-----------------|-------------|-------------|-----------------|----------------------------------|
| `OWNS`          | Subscriber  | Phone       | —               | Subscriber owns a phone number   |
| `USES_DEVICE`   | Phone       | Device      | —               | Phone uses a device (IMEI)       |
| `USES_IP`       | Phone       | IP          | —               | Phone connects to an IP address  |
| `VISITS`        | Phone       | URL         | —               | Phone visits a URL               |
| `CALLS`         | Call        | Phone       | `direction`     | Call involves source/target      |

### Edge Counts (from synthetic data)

- OWNS: ~4,000
- USES_DEVICE: ~6,000+
- USES_IP: ~4,000+
- VISITS: ~10,000+
- CALLS: ~1,600,000 (each call → source + target = 2 edges)

---

## Phishing Signal Patterns

The graph structure encodes phishing signal through **coordinated patterns**:

1. **Shared Devices**: Multiple phishing phones share the same IMEI
2. **Shared IPs**: Multiple phishing phones connect from the same IP
3. **Shared URLs**: Multiple phishing phones visit the same phishing URLs
4. **Campaign Calls**: Phishing phones call each other at high rates
5. **Temporal Burstiness**: Phishing calls cluster in short time windows

These patterns are detectable by graph-based features (degree, clustering, shared neighbors).

---

## Example Cypher Queries

```cypher
-- Find phones sharing the same device
MATCH (p1:Phone)-[:USES_DEVICE]->(d:Device)<-[:USES_DEVICE]-(p2:Phone)
WHERE p1.phone_id < p2.phone_id AND d.is_phishing = true
RETURN p1.phone_id, p2.phone_id, d.imei
LIMIT 20;

-- Find phishing campaign clusters
MATCH (c:Call)-[:SOURCE]->(p:Phone)
WHERE c.is_phishing = true
RETURN p.phone_id, count(c) AS call_count
ORDER BY call_count DESC
LIMIT 10;

-- Find URLs visited by multiple phones
MATCH (p:Phone)-[:VISITS]->(u:URL)
WHERE u.is_phishing = true
RETURN u.url, count(p) AS visitor_count
ORDER BY visitor_count DESC
LIMIT 10;
```

---

## Feature Space (for GNN)

Each node will have the following features for the GNN:

| Feature                | Description                                        |
|------------------------|----------------------------------------------------|
| `degree`               | Total number of edges (all types)                  |
| `in_degree`            | Incoming edges                                      |
| `out_degree`           | Outgoing edges                                      |
| `unique_neighbors`     | Number of distinct neighbor nodes                   |
| `shared_device_count`  | Number of phones sharing the same device           |
| `shared_ip_count`      | Number of phones sharing the same IP               |
| `url_visit_count`      | Number of URLs visited                             |
| `avg_call_duration`    | Average call duration (for Call nodes)              |
| `call_hour_entropy`    | Entropy of call hour distribution                   |
| `is_vpn`               | Whether IP uses VPN (binary)                       |
| `account_age_months`   | Subscriber account age (normalized)                |
