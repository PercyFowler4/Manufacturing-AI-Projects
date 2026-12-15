# Manufacturing AI Projects

[![tests](https://github.com/PercyFowler4/Manufacturing-AI-Projects/actions/workflows/tests.yml/badge.svg)](https://github.com/PercyFowler4/Manufacturing-AI-Projects/actions/workflows/tests.yml)

**Percy Fowler IV** · Maintenance Unit Leader, automotive engine plant · B.S. Software Engineering, Lawrence Technological University · M.S. Artificial Intelligence (in progress), University of Michigan-Dearborn

I run a maintenance crew on CNC machines, PLCs and robots, and I write software. These projects take problems I deal with on the plant floor and solve them with code and machine learning.

## Projects

| Project | What it does | Built with |
|---|---|---|
| [Predictive Maintenance: Remaining Useful Life](predictive-maintenance-rul/) | Predicts how many cycles each engine has left before failure from sensor data, then ranks the fleet into a maintenance schedule. 19.9 RMSE on held-out engines. | Python, scikit-learn, pandas, NASA C-MAPSS |
| PLC Downtime Tracker *(in progress)* | Reads live machine data from a simulated PLC over Modbus TCP, logs every fault, and shows downtime, MTBF and MTTR on a live dashboard. | Python, Modbus TCP, SQLite, Flask |

Each project folder has its own README with results, charts and instructions to run it.
