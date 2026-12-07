-- Optional: the backend creates this table automatically on startup.
-- Run this only if you want to create it by hand (e.g. in pgAdmin).

CREATE TABLE IF NOT EXISTS detected_objects (
    id          SERIAL PRIMARY KEY,
    object_name VARCHAR NOT NULL,
    image_path  VARCHAR NOT NULL,
    confidence  DOUBLE PRECISION,
    timestamp   TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_detected_objects_object_name ON detected_objects (object_name);
CREATE INDEX IF NOT EXISTS ix_detected_objects_timestamp   ON detected_objects (timestamp);

-- Handy queries for testing
-- SELECT * FROM detected_objects ORDER BY timestamp DESC;
-- SELECT * FROM detected_objects WHERE object_name = 'keys' ORDER BY timestamp DESC LIMIT 1;
