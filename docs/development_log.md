# Development Log

## Stage 0 — Application skeleton

### Goal
Create a usable offline prototype interface before adding live monitoring.

### Included
- Sidebar navigation
- Synthetic demo traffic
- CSV upload
- Basic traffic feature recognition
- Isolation Forest anomaly detection
- Overview charts and summary metrics
- Traffic search and filters
- Alert investigation view
- CSV exports
- About page with limitations

### Validation to complete
- [ ] Install dependencies successfully
- [ ] Launch the app
- [ ] Check all pages with demo data
- [ ] Upload a small CSV and inspect results
- [ ] Record any errors and screenshots
- [ ] Test using a public labeled dataset before making performance claims

### Known limitations
- Demo data is synthetic.
- The model's risk score is a relative ranking, not an attack probability.
- Live monitoring is not implemented.
- Detection quality has not yet been validated on a real labeled dataset.
