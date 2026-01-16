"""
Lab: Build a Structured Prompt System

Learning objectives:
- Design few-shot prompt templates
- Implement tool calling schemas
- Build a prompt registry
"""

from typing import List, Dict, Any
from dataclasses import dataclass
import json


@dataclass
class Tool:
    """Tool schema for function calling."""
    name: str
    description: str
    parameters: Dict[str, Any]


class PromptSystem:
    """Structured prompt builder with few-shot examples and tools."""
    
    def __init__(self):
        self.tools: List[Tool] = []
        self.examples: List[Dict[str, str]] = []
    
    def add_tool(self, tool: Tool):
        """Add a tool to the system."""
        self.tools.append(tool)
    
    def add_example(self, input_text: str, output_text: str):
        """Add a few-shot example."""
        self.examples.append({"input": input_text, "output": output_text})
    
    def build_prompt(self, user_input: str, system_message: str = None) -> str:
        """Build a complete prompt."""
        parts = []
        
        if system_message:
            parts.append(f"[SYSTEM]\n{system_message}\n")
        
        if self.tools:
            parts.append("[AVAILABLE TOOLS]")
            for tool in self.tools:
                parts.append(f"- {tool.name}: {tool.description}")
                parts.append(f"  Parameters: {json.dumps(tool.parameters, indent=2)}")
            parts.append("")
        
        if self.examples:
            parts.append("[EXAMPLES]")
            for ex in self.examples:
                parts.append(f"User: {ex['input']}")
                parts.append(f"Assistant: {ex['output']}\n")
        
        parts.append(f"[TASK]\nUser: {user_input}")
        parts.append("Assistant:")
        
        return "\n".join(parts)


def main():
    """Demonstrate prompt system."""
    print("Structured Prompt System Demo\n")
    
    # Initialize system
    system = PromptSystem()
    
    # Add tools
    system.add_tool(Tool(
        name="get_weather",
        description="Get current weather for a location",
        parameters={"type": "object", "properties": {"location": {"type": "string"}}}
    ))
    
    # Add few-shot examples
    system.add_example(
        "What's the weather in Paris?",
        "Tool: get_weather(location='Paris')"
    )
    
    # Build prompt
    prompt = system.build_prompt(
        "How's the weather in London?",
        system_message="You are a helpful assistant that uses tools to answer questions."
    )
    
    print(prompt)


if __name__ == "__main__":
    main()
