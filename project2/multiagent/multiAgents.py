# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]
        # get all remaining food positions and find distance to nearest food
        foodList = newFood.asList()
        if foodList:
            minFoodDist = min([manhattanDistance(newPos, food) for food in foodList])
        else:
            minFoodDist = 0

        nearestGhostDist = min([manhattanDistance(newPos, ghost.getPosition()) for ghost in newGhostStates])
        if nearestGhostDist == 0:
            return float('-inf')
        foodScore = (1 / minFoodDist) if minFoodDist > 0 else 0 # closer food gives higher score via reciprocal distance
        if nearestGhostDist <= 2: # penalize heavily if ghost is too close, mildly otherwise
            ghostScore = -1000
        else:
            ghostScore = -(1 / nearestGhostDist)

        score = successorGameState.getScore() + foodScore + ghostScore
        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        def minimax(state, agentIndex, depth):
            # stop recursing at terminal states or depth limit
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)
            
            numAgents = state.getNumAgents()
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth
            
            # pacman's turn maximize
            if agentIndex == 0:
                return max(minimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                           for action in state.getLegalActions(agentIndex))
            # ghost's turn minimize
            else:
                return min(minimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                           for action in state.getLegalActions(agentIndex))
        
        legalActions = gameState.getLegalActions(0)
        return max(legalActions, key=lambda action: minimax(
            gameState.generateSuccessor(0, action), 1, 0))

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        def alphabeta(state, agentIndex, depth, alpha, beta):
            # terminal check
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)
        
            numAgents = state.getNumAgents() # cycle to next agent and increment depth when all agents have moved
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth
            
            # pacman's turn maximize
            if agentIndex == 0:
                v = float('-inf')
                for action in state.getLegalActions(agentIndex):
                    v = max(v, alphabeta(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth, alpha, beta))
                    if v > beta:  # prune
                        return v
                    alpha = max(alpha, v)
                return v
                # ghost's turn minimize
            else:
                v = float('+inf')
                for action in state.getLegalActions(agentIndex):
                    v = min(v, alphabeta(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth, alpha, beta))
                    if v < alpha:  # prune
                        return v
                    beta = min(beta, v)
                return v
        legalActions = gameState.getLegalActions(0)
        bestAction = None
        alpha = float('-inf')
        beta = float('+inf')

        for action in legalActions:
            v = alphabeta(gameState.generateSuccessor(0, action), 1, 0, alpha, beta)
            if v > alpha:
                alpha = v
                bestAction = action

        return bestAction

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """
    def getAction(self, gameState: GameState):
        
        def expectimax(state, agentIndex, depth):
            # same terminal check as minimax
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)
            numAgents = state.getNumAgents()
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth
            
            # pacman's turn basically same as minimax
            if agentIndex == 0:
                v = float('-inf')
                for action in state.getLegalActions(agentIndex):
                    v = max(v, expectimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth,))
                return v
            # ghost's turn average instead of min
            else:
                actions = state.getLegalActions(agentIndex)
                total = sum(expectimax(state.generateSuccessor(agentIndex, action), nextAgent, nextDepth)
                            for action in actions)
                return total / len(actions)
        
        legalActions = gameState.getLegalActions(0)
        return max(legalActions, key=lambda action: expectimax(
            gameState.generateSuccessor(0, action), 1, 0))

def betterEvaluationFunction(currentGameState: GameState):
        # get pacman position, food grid, and ghost states from current state
        newPos = currentGameState.getPacmanPosition()
        newFood = currentGameState.getFood()
        newGhostStates = currentGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        foodList = newFood.asList()
        # find nearest food distance for reciprocal scoring
        if foodList:
            minFoodDist = min([manhattanDistance(newPos, food) for food in foodList])
        else:
            minFoodDist = 0
        ghostScore = 0
        # chase scared ghosts, avoid active ones with threshold penalty
        for ghost in newGhostStates:
            dist = manhattanDistance(newPos, ghost.getPosition())
            if ghost.scaredTimer > 0:
                ghostScore += (1 / dist) if dist > 0 else 0
            else:
                if dist == 0:
                    return float('-inf')
                elif dist <= 2:
                    ghostScore -= 1000
                else:
                    ghostScore -= (1 / dist)
        foodScore = (1 / minFoodDist) if minFoodDist > 0 else 0
        score = currentGameState.getScore() + foodScore + ghostScore - len(foodList) # combine score with food incentive, ghost term, and food count penalty
        return score

# Abbreviation
better = betterEvaluationFunction
