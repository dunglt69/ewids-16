# Security and privacy

EWIDS-16 is a research prototype. Operate it only in an authorized environment. Treat an alarm as a reason to inspect the network. A reported SSID or BSSID can be spoofed.

## Trust boundaries

- The USB UART accepts commands without authentication. Restrict physical access. Anyone with serial access can change modes, control alerts, or reset calibration. Do not expose this port over a network.
- Treat received frames, SSIDs, and captures as untrusted. The software processes frames locally. Serial telemetry and saved captures may contain network identifiers. Keep raw logs private.
- Calibration assumes a representative clean interval. CRC detects accidental corruption and provides no authentication. Protect the board and its flash.
- Load models, build scripts and dependencies only from trusted sources. Verify release hashes locally. The development configuration does not establish a signed boot chain.

## Reporting

Report suspected vulnerabilities privately to the repository owner. Include the revision, affected component and a minimal sanitized test. Omit real network identifiers, credentials and raw traffic.
