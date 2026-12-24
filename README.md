# Moonshot railway design (practice score 70.2)

Candidate Steiner nodes sit on the densest population cells, and track segments between nearby nodes are added greedily from a peak spanning tree by benefit per km, counting newly covered people, reduced peak-to-peak detour, and bridge track eliminated. The network is then pruned to safety targets (people near track, detour, cut-off share, treating all 50 peaks as counted), improved by destroy-and-repair local search and degree-2 shortcuts, and the best of several node-pool sizes is kept.

Pruning the grown network back to the safety targets saved the most track, removing segments whose coverage, detour and resilience contribution was already duplicated by neighbouring loops.

It may fail in a city whose real railway already puts more than about 76% of people within 1 km of track, or in a very diffuse polycentric city where reaching that coverage needs far more track than the real network has.
