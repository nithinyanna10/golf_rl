"""
Random agent for Franka Golf RL
Serves as a baseline for comparison
"""

import numpy as np
from .base_agent import BaseAgent

class RandomAgent(BaseAgent):
    """Random agent that takes random actions"""
    
    def __init__(self, action_space, observation_space, **kwargs):
        super().__init__(action_space, observation_space, **kwargs)
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Take a random action
        
        Args:
            observation: Current environment observation (unused)
            deterministic: Whether to use deterministic policy (unused)
            
        Returns:
            Random action from action space
        """
        return self.action_space.sample()
    
    def get_info(self) -> dict:
        """Get agent information"""
        info = super().get_info()
        info["agent_type"] = "RandomAgent"
        return info
