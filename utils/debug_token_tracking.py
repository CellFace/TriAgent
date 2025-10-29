#!/usr/bin/env python3
"""
Debug script to test token usage tracking with different approaches.
"""

import asyncio
import sys
from pathlib import Path

# Add framework to path
framework_dir = Path(__file__).parent.parent
sys.path.insert(0, str(framework_dir))

from .llm_config import get_llm
from langchain_core.messages import HumanMessage, SystemMessage


async def test_direct_usage_metadata():
    """Test UsageMetadataCallbackHandler directly."""
    print("🧪 Testing UsageMetadataCallbackHandler directly...")
    
    try:
        from langchain_core.callbacks import UsageMetadataCallbackHandler
        
        model = get_llm("claude-4-sonnet", max_tokens=100)
        callback = UsageMetadataCallbackHandler()
        
        response = await model.ainvoke(
            [
                SystemMessage(content="You are a helpful assistant."),
                HumanMessage(content="What is 2+2? Answer briefly.")
            ],
            config={"callbacks": [callback]}
        )
        
        print(f"Response: {response.content}")
        print(f"Usage Metadata: {callback.usage_metadata}")
        
        if hasattr(response, 'usage_metadata'):
            print(f"Response Usage Metadata: {response.usage_metadata}")
        
        if hasattr(response, 'response_metadata'):
            print(f"Response Metadata: {response.response_metadata}")
            
    except Exception as e:
        print(f"❌ Error: {e}")


async def test_openai_direct():
    """Test OpenAI model directly with stream_usage."""
    print("\n🧪 Testing OpenAI model directly...")
    
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.callbacks import UsageMetadataCallbackHandler
        
        model = ChatOpenAI(
            model="gpt-4o-mini",
            max_tokens=100,
            stream_usage=True
        )
        
        callback = UsageMetadataCallbackHandler()
        
        response = await model.ainvoke(
            [HumanMessage(content="What is 2+2? Answer briefly.")],
            config={"callbacks": [callback]}
        )
        
        print(f"Response: {response.content}")
        print(f"Usage Metadata: {callback.usage_metadata}")
        
        if hasattr(response, 'usage_metadata'):
            print(f"Response Usage Metadata: {response.usage_metadata}")
        
        if hasattr(response, 'response_metadata'):
            print(f"Response Metadata: {response.response_metadata}")
            
    except Exception as e:
        print(f"❌ Error: {e}")


async def test_bedrock_direct():
    """Test Bedrock model directly."""
    print("\n🧪 Testing Bedrock model directly...")
    
    try:
        from langchain_aws import ChatBedrock
        from langchain_core.callbacks import UsageMetadataCallbackHandler
        import boto3
        
        bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
        model = ChatBedrock(
            client=bedrock_client,
            model_id="anthropic.claude-3-5-sonnet-20241022",
            model_kwargs={"max_tokens": 100}
        )
        
        callback = UsageMetadataCallbackHandler()
        
        response = await model.ainvoke(
            [HumanMessage(content="What is 2+2? Answer briefly.")],
            config={"callbacks": [callback]}
        )
        
        print(f"Response: {response.content}")
        print(f"Usage Metadata: {callback.usage_metadata}")
        
        if hasattr(response, 'usage_metadata'):
            print(f"Response Usage Metadata: {response.usage_metadata}")
        
        if hasattr(response, 'response_metadata'):
            print(f"Response Metadata: {response.response_metadata}")
            
    except Exception as e:
        print(f"❌ Error: {e}")


async def main():
    """Run all debug tests."""
    await test_direct_usage_metadata()
    await test_openai_direct()
    await test_bedrock_direct()
    
    print("\n🎉 Debug tests completed!")


if __name__ == "__main__":
    asyncio.run(main())
