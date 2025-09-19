"""
Heuristic agent for Franka Golf RL
Implements a simple rule-based policy
"""

import numpy as np
from .base_agent import BaseAgent
from environment.observation_parser import ObservationParser

class HeuristicAgent(BaseAgent):
    """Heuristic agent with simple rule-based policy"""
    
    def __init__(self, action_space, observation_space, **kwargs):
        super().__init__(action_space, observation_space, **kwargs)
        self.parser = ObservationParser()
        self.grasped = False
        self.hit_attempted = False
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Choose action based on simple heuristics
        
        Args:
            observation: Current environment observation
            deterministic: Whether to use deterministic policy (unused)
            
        Returns:
            Action to take
        """
        # Parse observation
        obs_components = self.parser.parse(observation)
        distances = self.parser.get_distances(observation)
        
        # Initialize action
        action = np.zeros(7)
        
        if not self.grasped:
            # Phase 1: Move towards club
            ee_pos = obs_components.joint_positions[:3]
            club_pos = obs_components.club_position
            
            # Calculate direction to club
            direction = club_pos - ee_pos
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            # Set position action
            action[:3] = direction * 0.1  # Small step towards club
            
            # Try to grasp when close
            if distances['ee_to_club'] < 0.2:
                action[6] = -1  # Close gripper
                self.grasped = True
                
        elif not self.hit_attempted:
            # Phase 2: Move towards ball
            ee_pos = obs_components.joint_positions[:3]
            ball_pos = obs_components.ball_position
            
            # Calculate direction to ball
            direction = ball_pos - ee_pos
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            # Set position action
            action[:3] = direction * 0.1
            
            # Try to hit ball when close
            if distances['ee_to_ball'] < 0.3:
                # Swing action towards hole
                hole_pos = obs_components.hole_position
                swing_direction = hole_pos - ball_pos
                swing_direction = swing_direction / (np.linalg.norm(swing_direction) + 1e-8)
                
                action[:3] = swing_direction * 0.3  # Stronger hit
                self.hit_attempted = True
                
        else:
            # Phase 3: Fine-tune ball position
            ball_pos = obs_components.ball_position
            hole_pos = obs_components.hole_position
            
            # Move towards ball if it's far from hole
            if distances['ball_to_hole'] > 0.1:
                direction = ball_pos - obs_components.joint_positions[:3]
                direction = direction / (np.linalg.norm(direction) + 1e-8)
                action[:3] = direction * 0.05  # Small adjustments
            else:
                # Small random movements to avoid getting stuck
                action[:3] = np.random.normal(0, 0.02, 3)
        
        # Clip action
        action = np.clip(action, -1, 1)
        
        return action
    
    def reset(self):
        """Reset agent state between episodes"""
        super().reset()
        self.grasped = False
        self.hit_attempted = False
    
    def get_info(self) -> dict:
        """Get agent information"""
        info = super().get_info()
        info["agent_type"] = "HeuristicAgent"
        info["grasped"] = self.grasped
        info["hit_attempted"] = self.hit_attempted
        return info
