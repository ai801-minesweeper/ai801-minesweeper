1.	Project title: 
Benchmarking Heuristic and Reinforcement Learning Approaches in Minesweeper
2.	Team members (full names and emails)
Shrushti Mardikar  shrushti.mardikar@psu.edu
Shawn Fisher  sff5464@psu.edu
Guillermo Valencia Cantu gzv5071@psu.edu
3.	Project contact person (full name)
Guillermo Valencia Cantu

4.	Short description: AI problem (Game related) and expected results
4.1 AI Problem Overview:
This project investigates autonomous decision-making in partially observable, mathematically hard grid games by contrasting logical deduction with deep reinforcement learning in the game of Minesweeper. Verifying whether a partially uncovered board configuration is mathematically consistent was proven to be NP-complete (Kaye, 2000).
Gameplay follows two operational approaches:
1.	Deterministic Deduction: Using local numeric clues to identify provably safe cells (P(Mine) = 0) or confirmed mines (P(Mine) = 1)

2.	Probabilistic Risk Minimization: 50/50 guesses or unconstraind frontiers where deductive logic fails and an agent must select the action that minimizes marginal failure probability.
To benchmark these challenges, we will design and deploy two contrasting architectures within an identical simulation environment:
•	Approach A  (Heuristic & Probabilistic Engine): A propositional logic knowledge base performing iterative subset-difference resolution, paired with a Constraint Satisfaction Problem (CSP) / marginal probability estimator that resolves deadlocks by computing survival likelihoods.
•	Approach B (Deep Reinforcement Learning):  A Deep Q-Network (DQN) featuring a spatial Convolutional Neural Network (CNN) to evaluate board configurations directly from experience.
We will run 1,000 trials per preset (beginner 9x9 grid, intermediate 16x16 and expert 16x30 ).

4.2 Expected Results

•	Win rates across board sizes: We will evaluate the performance of both agents and measure their success rates on beginner (9 x 9), intermediate (16 x 16) and expert (16 x 30). Performance of both is expected to drop as boards get larger. 

•	Sample Efficiency vs. Prior Knowledge:  The Heuristic engine requires zero training episodes to achieve peak performance because rules are explicitly coded. On the other hand, DRL agent will require tens of thousands of environment interactions just to infer basic adjacency relations.

5.	AI project topic: (Type of Game design: Initial State, State spaces, Action space, Transition model, reward. Single agent/multi-agent etc.)
Our project will cover topics such as:
•	Knowledge-Based systems and propositional logic
•	Constraint Satisfaction Problems
•	Uncertainty handling & Bayesian inference
•	Deep reinforcement learning (DRL)
Game Design:
Initial State: An R x C grid initialized entirely to Unopened. Exactly M hidden mines are placed uniformly at random.
State Space vs Observable Space:  
1.	Latent True State: The game is partially observable; the full state exists ‘under the hood’ but it is hidden from the player.
2.	Observable Space: Represents the information displayed on the player’s screen at any given turn t. (Tiles marked with a flag, tiles unopened, tiles opened and displays its numeric clue from 0 to 8)
3.	Action Space: To prevent invalid clicks on already opened tiles we will apply a dynamic Boolean action mask.  Mask = 1 if tile is unrevealed and 0 otherwise.
4.	Transition Model: Transitions are deterministic given the underlying mine layout. Terminal Loss if the agent triggers a mine, Clue Reveal or when the total count of revealed cells reaches (R x C) – M the game transitions to terminal Win.
5.	Reward Function:  +100 if all non-mine cells are cleared. – 100 if mine is detonated, +1.0 x ∆opened for safe reveals.
6.	Agent Multiplicity: Single agent operating in a stochastic, partially observable single-player environment.


6.	Tasks, schedule of tasks, milestones, matrix of task/ responsibility (who does what, workload,  etc), list of deliverables.
 


7.	References
    Will add a few here…

