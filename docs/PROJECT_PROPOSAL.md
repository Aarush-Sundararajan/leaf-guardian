# LEAF Guardian: project proposal

Aarush Sundararajan, in partnership with CA LEAF (California native plant restoration).
Last updated December 2026.

## Summary

Small restoration nonprofits plant thousands of native plants and then check on them a few times a year, on foot, by eye. Plants that start to struggle between visits often die before anyone notices.

LEAF Guardian is a low-cost drone system for these groups. A drone photographs a planting site from above, software stitches the photos into one map and scores plant health across it, and the output is a map and a short report saying where to look first. The hardware target is a few hundred dollars, set against thousands per survey for a hired service or $18,000 and up for a commercial multispectral drone.

In one sentence: I want a volunteer with no botany or drone training to be able to survey a site in under an hour and know which areas need attention.

## The problem

### Who has it

The person I am building for is the site coordinator at a small environmental nonprofit like CA LEAF. Typically they:

- look after 5 to 20 planting sites
- work with a budget of roughly $30,000 to $150,000 a year, most of it spent on plants and events
- rely on a few trained volunteers plus occasional helpers
- check plants by walking each site, one to three times a year
- have no sensors, no satellite subscription and no money for either

Community gardens, parks departments and university field groups have a smaller version of the same problem.

### Why it matters

Fewer people means fewer visits, and every hour spent looking for problems is an hour not spent fixing them. Plant decline also follows a timeline that monthly or yearly visits do not match:

| Time after stress begins | What the plant looks like | Can it be saved? |
|:--|:--|:--|
| About 2 months | Normal to the eye; stress shows in near-infrared | Yes, easily |
| About 3 months | Slight yellowing | Yes, with watering |
| About 4 months | Browning, root damage | Unlikely |
| About 6 months | Dead by the next visit | No |

The window where action works can pass with nobody on site. The group loses the plant, the volunteer hours that went into planting it, and grant-funded progress.

### What exists now

| Option | Cost | Training | Detail | How often | Why it falls short |
|:--|:--|:--|:--|:--|:--|
| Walking the site | Volunteer time | Some plant knowledge | Single plants, but subjective | 1 to 3 times a year | Slow, inconsistent, no record, misses early stress |
| Satellite (Sentinel-2, Planet) | Free to about $1,500 a month | GIS skills | 3 to 10 m per pixel | Every few days, weather allowing | A pixel is bigger than a cluster of seedlings |
| Farm drone (DJI Agras T40) | $20,000 to $26,500 | FAA Part 107, mission planning | Centimeters | Any time | Costs more than a small group's yearly budget |
| Survey company (Zeitview) | $300 to $5,000 per survey | None | High | 1 to 3 weeks to schedule | Too costly and slow to repeat |
| LEAF Guardian | About $400 to $660 once | Run one program | Single plants | Any time | Still being proven; see below |

The real competitor is a volunteer walking the site. LEAF Guardian has to be cheaper and easier than the technical options and more consistent than the manual one.

## The approach

1. Plan a grid of photo points over the site.
2. Fly it. The goal is fully autonomous flight; for now I fly a camera drone by hand.
3. Take a straight-down photo at each point.
4. Stitch the photos into one map using the GPS position saved in each file.
5. Score plant health across the map with a neural network.
6. Report the result as a color-coded map and a ranked list of areas to check.

Each area is rated Healthy, Monitor, Action Needed or Critical, with a suggested action for each.

The health model is a ConvNeXt-Tiny network fine-tuned on about 72,000 public photos labeled healthy or stressed, including California native plants and overhead drone images. On top of it there are two tools CA LEAF asked for: a per-tree check for limb dieback (they have Eutypa in their apricot trees) and a cover crop check that tracks growth and flowering to time termination.

## Where the project is

Working:

- Stitching by GPS and scoring of a full site image, shown on a real flight of 52 photos over two zones on 28 Nov 2026.
- A health model that gets 96.7% on held-out test photos, 90% on California natives and 99.7% on overhead tree crowns.
- The cover crop check, which gave a sensible baseline on a real field (about 7% green cover, still establishing).
- Autonomous grid flight on a small indoor drone (DJI Tello).
- A local web app for running the analysis on any photo.

Not working yet:

- The tree dieback check failed on its first real flight. The trees were dropping leaves and the tool read bare soil as dead canopy. It has only passed a mock test.
- Autonomy and a good camera are on two different drones. The Tello flies itself but cannot look down. The Mini 4K has the camera but has to be flown by hand.
- The model has no near-infrared input, so it cannot see stress before it is visible.
- Nothing has been checked against an expert's judgment on a real site.

## What counts as success

Version 1 is a proof of concept. It works if someone can watch a demonstration and agree that the drone surveyed a site, the photos became one correct map, the health ratings match what a person sees, and the report says clearly where to go.

Later versions:

| Version | Goal | Main additions |
|:--|:--|:--|
| 2 | Less manual work | GPS waypoint flight on a custom drone, near-infrared camera, better overlap handling |
| 3 | Better accuracy | Model fine-tuned on my own labeled site photos, severity scale, confidence |
| 4 | Usable day to day | Dashboard, history per site, reports a group can hand to a funder |

## How I will measure it

Claims like "cheaper", "less training" and "catches problems earlier" need numbers.

| Measure | How |
|:--|:--|
| Survey time | Time a full drone survey against a walk-through of the same site |
| Volunteer effort | Person-hours per survey, before and after |
| Training needed | Time for a first-time volunteer to complete a survey |
| Accuracy | Agreement between the tool's ratings and an expert's on the same zones |
| Early detection | Stop watering a test patch, survey it regularly, and record how many days before visible symptoms the tool flags it |
| Cost | Total hardware and software cost against the alternatives |

I have started collecting feedback from the people who would use it. CA LEAF's first requests (Eutypa in apricots, cover crop timing) changed what I built in November. I plan to keep asking the same questions of other groups: how they monitor now, what is hardest, how long it takes, and whether this would actually help.

## Timeline

| When | What |
|:--|:--|
| Summer 2026 (done) | Satellite pipeline, photo stitching, rule-based scoring, Tello grid flights |
| Fall 2026 (done) | Health model v1 to v3, site analysis tools, web app, first field flight |
| Winter 2026 to 27 | Repeat flights with proper overlap, label my own photos, build the custom drone |
| Spring and summer 2027 | GPS waypoint surveys at CA LEAF sites, near-infrared camera, re-test tree dieback in leaf, early-detection experiment |
| After that | Paper and a public labeled dataset |

## Budget

| Item | Cost | Status |
|:--|:--|:--|
| DJI Tello with batteries | about $150 | Have it |
| DJI Mini 4K and microSD card | about $299 | Have it |
| F450 kit: frame, motors, Pixhawk flight controller, GPS, battery, radio | about $396 | Planned |
| Raspberry Pi 4, NoIR camera, filter, telemetry radio, mount | about $182 | Planned |
| Spare battery, props, multimeter | about $80 | Planned |

The custom drone comes to about $660.

## Risks

| Risk | Plan |
|:--|:--|
| The drone build takes longer than expected | Keep flying the Mini 4K by hand; a waypoint-capable consumer drone is the fallback |
| The model is unreliable on real sites | Label my own overhead photos and fine-tune; report confidence; add near-infrared |
| Too little labeled data | Every flight gets labeled with the tool I already built |
| Wind, GPS drift, battery limits | Fly small blocks, test missions in a simulator first |
| Safety and rules | FAA registration is done; manual override on every flight; fly only where allowed |

## What I hope comes out of it

- A working, documented system a small nonprofit could run for a few hundred dollars.
- Measured results from real CA LEAF sites.
- A labeled set of California native plant health photos. None exists publicly today.
- A paper describing the method and how it compares with satellite and manual monitoring.

Code, results and design history are in the [main README](../README.md).
