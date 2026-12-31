SELECT
    category,
    System.Timestamp() AS window_end,
    COUNT(*) AS EventVolume,
    AVG(metric_value) AS AvgMetricValue,
    MAX(latency_ms) AS MaxLatencyMs
INTO sinkout
FROM eventsin TIMESTAMP BY event_timestamp
GROUP BY category, TUMBLINGWINDOW(second, 10)
