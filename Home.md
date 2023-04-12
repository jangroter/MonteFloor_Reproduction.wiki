Welcome to the MonteFloor_Reproduction wiki!
This wiki/blogpost will cover why the reproduction project was done, how the reproducibility was achieved, and will cover some important outputs and insights.

# Introduction
In recent months, Machine Learning has received a surge in interest. Research output within this field is only growing, and while this is a net positive, several concerning trends are also coming about as a result of this rapid growth and development [Z. C. Lipton et al., Troubling Trends in Machine Learning Scholarship]. To ensure that ML research is both transparent and reproducible, good practices need to be followed, one of which is reproducibility of results. This blogpost will cover **MonteFloor**, a state-of-the art floor plan reconstruction project, and show how some of its results were reproduced by breaking the project down into simpler blocks.

# Montefloor
MonteFloor [ref], as mentioned, is a floor plan reconstruction algorithm. 3D point clouds are used as an input, from which density maps are derived. These are then segmented into room masks by Mask R-CNN [ref], polygonised minimally (using the Ramer-Douglas-Peucker algorithm) to generate room proposals, the optimum of which is found using a Monte Carlo Tree Search algorithm.

# Reproduction Project Scope and Method`



