# llama.cpp grid — 2026-11-25 15:54

Running sequentially — each combo is its own python subprocess so peak-RSS numbers don't carry over.

Peak RSS is the Python client only; model/server memory is excluded.

| model | quant | KV | scenario | pass | peak MB | ≥5GB | ≥6GB | wall s |
|---|---|---|---|---|---|---|---|---|
| bonsai1-ternary-pq2 | server | server/server | bars_sc_caltrain_chain | ✓ | 50 | 0 | 0 | 37.7 |
| bonsai1-ternary-pq2 | server | server/server | sky_is_blue_chain | ✗ | 50 | 0 | 0 | 26.2 |
| bonsai1-ternary-pq2 | server | server/server | restaurants_in_sf | ✓ | 50 | 0 | 0 | 13.6 |
| bonsai1-ternary-pq2 | server | server/server | nearby_stories_palo_alto | ✓ | 50 | 0 | 0 | 19.8 |
| bonsai1-ternary-pq2 | server | server/server | tell_me_about_palo_alto | ✓ | 50 | 0 | 0 | 9.7 |
| bonsai1-ternary-pq2 | server | server/server | compare_musk_bezos | ✓ | 50 | 0 | 0 | 9.9 |
| bonsai1-ternary-pq2 | server | server/server | relations_us_iran | ✓ | 50 | 0 | 0 | 10.1 |
| bonsai1-ternary-pq2 | server | server/server | narrate_hp_garage | ✓ | 50 | 0 | 0 | 8.4 |
| bonsai1-ternary-pq2 | server | server/server | what_is_here_in_sf | ✓ | 50 | 0 | 0 | 7.1 |
| bonsai1-ternary-pq2 | server | server/server | putin_biography_chain | ✓ | 50 | 0 | 0 | 19.2 |
| bonsai1-ternary-pq2 | server | server/server | alamo_history_chain | ✗ | 50 | 0 | 0 | 18.7 |
| bonsai1-ternary-pq2 | server | server/server | gravity_waves_creation | ✓ | 50 | 0 | 0 | 17.6 |
| bonsai1-ternary-pq2 | server | server/server | grav_waves_chain | ✓ | 50 | 0 | 0 | 18.2 |
| bonsai1-ternary-pq2 | server | server/server | wwi_vs_wwii_chain | ✗ | 50 | 0 | 0 | 35.2 |
| bonsai1-ternary-pq2 | server | server/server | french_revolution_chain | ✓ | 50 | 0 | 0 | 23.5 |
| bonsai1-ternary-pq2 | server | server/server | crispr_chain | ✗ | 50 | 0 | 0 | 16.9 |
