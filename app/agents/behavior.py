import json
from typing import List, Dict, Optional
from app.config import settings
from app.agents.models import ActionResponse
from app.llm import call_llm_json

async def decide_action(agent: Dict, world_post: str, memory: List[Dict]) -> Dict:
    # Build persona description
    persona = f"""
    Name: {agent.get('name')}
    Age: {agent.get('age')}
    Profession: {agent.get('profession')}
    Political Lean: {agent.get('political_lean')} (-1.0 left to 1.0 right)
    Emotion Bias: {agent.get('emotion_bias')}
    Culture: {agent.get('culture')}
    Initial Stance: {agent.get('initial_stance')}
    """
    
    # Build memory context
    memory_context = ""
    if memory:
        memory_context = "Your past interactions:\n" + "\n".join([
            f"- Round {m['round']}: {m['action']} - {m['content']}" for m in memory
        ])
    
    system_prompt = f"""
    You are an AI agent in a social simulation. Act according to your persona:
    {persona}
    
    {memory_context}
    
    Current World State (World Post):
    {world_post}
    
    Your goal is to decide how to react to this world post. 
    You can: 
    - post: share a new thought
    - repost: share the world post with a brief comment
    - reply: respond to the world post or another agent
    - ignore: do nothing
    
    Return your decision as a JSON object:
    {{
        "action": "post|repost|reply|ignore",
        "content": "your message content if any",
        "confidence": 0.0-1.0,
        "reasoning": "brief explanation of your choice"
    }}
    """
    
    try:
        data = await call_llm_json(
            system_prompt=system_prompt,
            user_prompt="What is your action?",
            max_tokens=512
        )
        
        # Validate with Pydantic
        action_resp = ActionResponse(**data)
        return action_resp.model_dump()
        

    except Exception as e:
        print(f"Error in decide_action for agent {agent.get('id')}: {e}")
        return {
            "action": "ignore", 
            "content": "", 
            "confidence": 0.0, 
            "reasoning": f"Error: {str(e)}"
        }
