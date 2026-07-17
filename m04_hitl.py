import os
from dotenv import load_dotenv
load_dotenv(override=False)
from llm_config import get_llm, print_mermaid
from dotenv import load_dotenv
load_dotenv("../.env")
from typing import Literal
from datetime import datetime
from pydantic import BaseModel
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from email_assistant.prompts import triage_system_prompt, triage_user_prompt, agent_system_prompt_hitl, default_background, default_triage_instructions, default_response_preferences, default_cal_preferences
from email_assistant.tools.default.prompt_templates import HITL_TOOLS_PROMPT
from email_assistant.schemas import State, RouterSchema, StateInput
from email_assistant.utils import parse_email, format_for_display, format_email_markdown

# Agent tools 
@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Write and send an email."""
    return f"Email sent to {to} with subject '{subject}' and content: {content}"

@tool
def schedule_meeting(
    attendees: list[str], subject: str, duration_minutes: int, preferred_day: datetime, start_time: int
) -> str:
    """Schedule a calendar meeting."""
    date_str = preferred_day.strftime("%A, %B %d, %Y")
    return f"Meeting '{subject}' scheduled on {date_str} at {start_time} for {duration_minutes} minutes with {len(attendees)} attendees"

@tool
def check_calendar_availability(day: str) -> str:
    """Check calendar availability for a given day."""
    return f"Available times on {day}: 9:00 AM, 2:00 PM, 4:00 PM"

@tool
class Question(BaseModel):
    """Question to ask user."""
    content: str
    
@tool
class Done(BaseModel):
    """E-mail has been sent."""
    done: bool
tools = [
    write_email, 
    schedule_meeting, 
    check_calendar_availability, 
    Question, 
    Done,
]

tools_by_name = {tool.name: tool for tool in tools}

llm = get_llm()
llm_router = llm.with_structured_output(RouterSchema) 
llm = get_llm()
llm_with_tools = llm.bind_tools(tools, tool_choice="required")

from rich.markdown import Markdown
Markdown(HITL_TOOLS_PROMPT)

def triage_router(state: State) -> Command[Literal["triage_interrupt_handler", "response_agent", "__end__"]]:
    """Analyze email content to decide if we should respond, notify, or ignore."""

    author, to, subject, email_thread = parse_email(state["email_input"])
    user_prompt = triage_user_prompt.format(
        author=author, to=to, subject=subject, email_thread=email_thread
    )
    email_markdown = format_email_markdown(subject, author, to, email_thread)
    system_prompt = triage_system_prompt.format(
        background=default_background,
        triage_instructions=default_triage_instructions
    )

    result = llm_router.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    classification = result.classification

    if classification == "respond":
        print("📧 Classification: RESPOND - This email requires a response")
        goto = "response_agent"
    
        update = {
            "classification_decision": classification,
            "messages": [{"role": "user",
                            "content": f"Respond to the email: {email_markdown}"
                        }],
        }
    elif classification == "ignore":
        print("🚫 Classification: IGNORE - This email can be safely ignored")
        goto = END
        update = {
            "classification_decision": classification,
        }

    elif classification == "notify":
        print("🔔 Classification: NOTIFY - This email contains important information") 
        goto = "triage_interrupt_handler"
        update = {
            "classification_decision": classification,
        }

    else:
        raise ValueError(f"Invalid classification: {classification}")
    return Command(goto=goto, update=update)

def triage_interrupt_handler(state: State) -> Command[Literal["response_agent", "__end__"]]:
    """Handles interrupts from the triage step."""

    author, to, subject, email_thread = parse_email(state["email_input"]) 
    email_markdown = format_email_markdown(subject, author, to, email_thread)
    messages = [{"role": "user",
                "content": f"Email to notify user about: {email_markdown}"
                }]

    # Create interrupt that is shown to the user
    request = {
        "action_request": {
            "action": f"Email Assistant: {state['classification_decision']}",
            "args": {}
        },
        "config": {
            "allow_ignore": True,  
            "allow_respond": True, 
            "allow_edit": False, 
            "allow_accept": False,  
        },
        "description": email_markdown,
    }

    response = interrupt([request])[0]
    if response["type"] == "response":
        # Add feedback to messages 
        user_input = response["args"]
        messages.append({"role": "user",
                        "content": f"User wants to reply to the email. Use this feedback to respond: {user_input}"
                        })
        goto = "response_agent"
    elif response["type"] == "ignore":
        goto = END
    else:
        raise ValueError(f"Invalid response: {response}")
    update = {
        "messages": messages,
    }

    return Command(goto=goto, update=update)

def llm_call(state: State):
    """LLM decides whether to call a tool or not."""

    return {
        "messages": [
            llm_with_tools.invoke(
                [
                    {"role": "system", "content": agent_system_prompt_hitl.format(tools_prompt=HITL_TOOLS_PROMPT, 
                                                                                background=default_background,
                                                                                response_preferences=default_response_preferences, 
                                                                                cal_preferences=default_cal_preferences)}
                ]
                + state["messages"]
            )
        ]
    }


def interrupt_handler(state: State) -> Command[Literal["llm_call", "__end__"]]:
    """Creates an interrupt for human review of tool calls"""
    result = []
    goto = "llm_call"

    for tool_call in state["messages"][-1].tool_calls:
        
        # Allowed tools for HITL
        hitl_tools = ["write_email", "schedule_meeting", "Question"]
        if tool_call["name"] not in hitl_tools:
            tool = tools_by_name[tool_call["name"]]
            observation = tool.invoke(tool_call["args"])
            result.append({"role": "tool", "content": observation, "tool_call_id": tool_call["id"]})
            continue
    
        email_input = state["email_input"]
        author, to, subject, email_thread = parse_email(email_input)
        original_email_markdown = format_email_markdown(subject, author, to, email_thread)
        tool_display = format_for_display(tool_call)
        description = original_email_markdown + tool_display
        if tool_call["name"] == "write_email":
            config = {
                "allow_ignore": True,
                "allow_respond": True,
                "allow_edit": True,
                "allow_accept": True,
            }
        elif tool_call["name"] == "schedule_meeting":
            config = {
                "allow_ignore": True,
                "allow_respond": True,
                "allow_edit": True,
                "allow_accept": True,
            }
        elif tool_call["name"] == "Question":
            config = {
                "allow_ignore": True,
                "allow_respond": True,
                "allow_edit": False,
                "allow_accept": False,
            }
        else:
            raise ValueError(f"Invalid tool call: {tool_call['name']}")
        request = {
            "action_request": {
                "action": tool_call["name"],
                "args": tool_call["args"]
            },
            "config": config,
            "description": description,
        }
        response = interrupt([request])[0]
        if response["type"] == "accept":
            tool = tools_by_name[tool_call["name"]]
            observation = tool.invoke(tool_call["args"])
            result.append({"role": "tool", "content": observation, "tool_call_id": tool_call["id"]})
                        
        elif response["type"] == "edit":
            tool = tools_by_name[tool_call["name"]]
            edited_args = response["args"]["args"]
            ai_message = state["messages"][-1] # Get the most recent message from the state
            current_id = tool_call["id"] # Store the ID of the tool call being edited
    
            updated_tool_calls = [tc for tc in ai_message.tool_calls if tc["id"] != current_id] + [
                {"type": "tool_call", "name": tool_call["name"], "args": edited_args, "id": current_id}
            ]
            result.append(ai_message.model_copy(update={"tool_calls": updated_tool_calls}))

        
            if tool_call["name"] == "write_email":

                observation = tool.invoke(edited_args)
                result.append({"role": "tool", "content": observation, "tool_call_id": current_id})
            
            elif tool_call["name"] == "schedule_meeting":
                observation = tool.invoke(edited_args)
                result.append({"role": "tool", "content": observation, "tool_call_id": current_id})
            
            else:
                raise ValueError(f"Invalid tool call: {tool_call['name']}")

        elif response["type"] == "ignore":
            if tool_call["name"] == "write_email":
                
                result.append({"role": "tool", "content": "User ignored this email draft. Ignore this email and end the workflow.", "tool_call_id": tool_call["id"]})
                goto = END
            elif tool_call["name"] == "schedule_meeting":
                
                result.append({"role": "tool", "content": "User ignored this calendar meeting draft. Ignore this email and end the workflow.", "tool_call_id": tool_call["id"]})
                
                goto = END
            elif tool_call["name"] == "Question":
                
                result.append({"role": "tool", "content": "User ignored this question. Ignore this email and end the workflow.", "tool_call_id": tool_call["id"]})
                goto = END
            else:
                raise ValueError(f"Invalid tool call: {tool_call['name']}")
            
        elif response["type"] == "response":
        
            user_feedback = response["args"]
            if tool_call["name"] == "write_email":
                result.append({"role": "tool", "content": f"User gave feedback, which can we incorporate into the email. Feedback: {user_feedback}", "tool_call_id": tool_call["id"]})
            elif tool_call["name"] == "schedule_meeting":
                result.append({"role": "tool", "content": f"User gave feedback, which can we incorporate into the meeting request. Feedback: {user_feedback}", "tool_call_id": tool_call["id"]})
            elif tool_call["name"] == "Question": 
                result.append({"role": "tool", "content": f"User answered the question, which can we can use for any follow up actions. Feedback: {user_feedback}", "tool_call_id": tool_call["id"]})
            else:
                raise ValueError(f"Invalid tool call: {tool_call['name']}")
        else:
            raise ValueError(f"Invalid response: {response}") 
    update = {
        "messages": result,
    }

    return Command(goto=goto, update=update)

from email_assistant.utils import show_graph


def should_continue(state: State) -> Literal["interrupt_handler", "__end__"]:
    """Route to tool handler, or end if Done tool called"""
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        for tool_call in last_message.tool_calls: 
            if tool_call["name"] == "Done":
                return END
            else:
                return "interrupt_handler"
    return END


agent_builder = StateGraph(State)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("interrupt_handler", interrupt_handler)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "interrupt_handler": "interrupt_handler",
        END: END,
    },
)


response_agent = agent_builder.compile()
print_mermaid(response_agent, "response_agent")


overall_workflow = (
    StateGraph(State, input=StateInput)
    .add_node(triage_router)
    .add_node(triage_interrupt_handler)
    .add_node("response_agent", response_agent)
    .add_edge(START, "triage_router")
    
)

email_assistant = overall_workflow.compile()
show_graph(email_assistant, xray=True)
print_mermaid(email_assistant, "email_assistant (HITL)")


import uuid
from langgraph.checkpoint.memory import InMemorySaver


Interrupt_Object = None

email_input_respond = {
    "to": "Lance Martin <lance@company.com>",
    "author": "Project Manager <pm@client.com>",
    "subject": "Tax season let's schedule call",
    "email_thread": "Lance,\n\nIt's tax season again, and I wanted to schedule a call to discuss your tax planning strategies for this year. I have some suggestions that could potentially save you money.\n\nAre you available sometime next week? Tuesday or Thursday afternoon would work best for me, for about 45 minutes.\n\nRegards,\nProject Manager"
}

checkpointer = InMemorySaver()
graph = overall_workflow.compile(checkpointer=checkpointer)
print_mermaid(graph, "graph")
thread_id_1 = uuid.uuid4()
thread_config_1 = {"configurable": {"thread_id": thread_id_1}}

print("Running the graph until the first interrupt...")
for chunk in graph.stream({"email_input": email_input_respond}, config=thread_config_1):
    if '__interrupt__' in chunk:
        Interrupt_Object = chunk['__interrupt__'][0]
        print("\nINTERRUPT OBJECT:")
        print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")

from langgraph.types import Command

if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print(f"\nSimulating user accepting the {Interrupt_Object.value[0]['action_request']} tool call...")
    for chunk in graph.stream(Command(resume=[{"type": "accept"}]), config=thread_config_1):
        if '__interrupt__' in chunk:
            Interrupt_Object = chunk['__interrupt__'][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")

if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print(f"\nSimulating user accepting the {Interrupt_Object.value[0]['action_request']} tool call...")
    for chunk in graph.stream(Command(resume=[{"type": "accept"}]), config=thread_config_1):
        if '__interrupt__' in chunk:
            Interrupt_Object = chunk['__interrupt__'][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")


state = graph.get_state(thread_config_1)
for m in state.values['messages']:
    m.pretty_print()

email_input_respond = {
    "to": "Lance Martin <lance@company.com>",
    "author": "Project Manager <pm@client.com>",
    "subject": "Tax season let's schedule call",
    "email_thread": "Lance,\n\nIt's tax season again, and I wanted to schedule a call to discuss your tax planning strategies for this year. I have some suggestions that could potentially save you money.\n\nAre you available sometime next week? Tuesday or Thursday afternoon would work best for me, for about 45 minutes.\n\nRegards,\nProject Manager"
}

# Compile the graph with new thread
checkpointer = InMemorySaver()
graph = overall_workflow.compile(checkpointer=checkpointer)
print_mermaid(graph, "graph")
thread_id_2 = uuid.uuid4()
thread_config_2 = {"configurable": {"thread_id": thread_id_2}}

print("Running the graph until the first interrupt...")
for chunk in graph.stream({"email_input": email_input_respond}, config=thread_config_2):
    if '__interrupt__' in chunk:
        Interrupt_Object = chunk['__interrupt__'][0]
        print("\nINTERRUPT OBJECT:")
        print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")


print("\nSimulating user editing the schedule_meeting tool call...")
edited_schedule_args = {
    "attendees": ["pm@client.com", "lance@company.com"],
    "subject": "Tax Planning Discussion",
    "duration_minutes": 30,  # Changed from 45 to 30
    "preferred_day": "2025-05-06",
    "start_time": 14 
}

print("\nAnswering the Question tool first...")

Interrupt_Object = None

for chunk in graph.stream(
    Command(
        resume=[
            {
                "type": "response",
                "args": "Tuesday afternoon works for me."
            }
        ]
    ),
    config=thread_config_2,
):
    print("=" * 50)
    print("NEXT ACTION:")
    print(Interrupt_Object.value[0]["action_request"])
    print("=" * 50)
    if "__interrupt__" in chunk:
        Interrupt_Object = chunk["__interrupt__"][0]
        print("\nINTERRUPT OBJECT:")
        print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")
        if 'response_agent' in chunk:
            chunk['response_agent']['messages'][-1].pretty_print()
    if '__interrupt__' in chunk:
        Interrupt_Object = chunk['__interrupt__'][0]
        print("\nINTERRUPT OBJECT:")
        print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")

print("\nEditing the schedule_meeting tool...")

for chunk in graph.stream(
    Command(
        resume=[
            {
                "type": "edit",
                "args": {
                    "args": edited_schedule_args
                }
            }
        ]
    ),
    config=thread_config_2,
):
    if "__interrupt__" in chunk:
        Interrupt_Object = chunk["__interrupt__"][0]
        print("\nINTERRUPT OBJECT:")
        print(Interrupt_Object.value[0]["action_request"])

edited_email_args = {
    "to": "pm@client.com",
    "subject": "Re: Tax season let's schedule call",
    "content": """Hello Project Manager,

Thank you for reaching out.

I scheduled a 30-minute call on Tuesday afternoon.

Looking forward to speaking with you.

Best,
Lance"""
}

print("\nEditing the write_email tool...")

for chunk in graph.stream(
    Command(
        resume=[
            {
                "type": "edit",
                "args": {
                    "args": edited_email_args
                }
            }
        ]
    ),
    config=thread_config_2,
):
    if "response_agent" in chunk:
        chunk["response_agent"]["messages"][-1].pretty_print()

    if "__interrupt__" in chunk:
        Interrupt_Object = chunk["__interrupt__"][0]
        print("\nINTERRUPT OBJECT:")
        print(Interrupt_Object.value[0]["action_request"])
    state = graph.get_state(thread_config_2)
    for m in state.values['messages']:
        m.pretty_print()


email_input_respond = {
    "to": "Lance Martin <lance@company.com>",
    "author": "Project Manager <pm@client.com>",
    "subject": "Tax season let's schedule call",
    "email_thread": "Lance,\n\nIt's tax season again, and I wanted to schedule a call to discuss your tax planning strategies for this year. I have some suggestions that could potentially save you money.\n\nAre you available sometime next week? Tuesday or Thursday afternoon would work best for me, for about 45 minutes.\n\nRegards,\nProject Manager"
}


checkpointer = InMemorySaver()
graph = overall_workflow.compile(checkpointer=checkpointer)
print_mermaid(graph, "graph")
thread_id_5 = uuid.uuid4()
thread_config_5 = {"configurable": {"thread_id": thread_id_5}}


print("Running the graph until the first interrupt...")
for chunk in graph.stream({"email_input": email_input_respond}, config=thread_config_5):
    if '__interrupt__' in chunk:
        Interrupt_Object = chunk['__interrupt__'][0]
        print("\nINTERRUPT OBJECT:")
        print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")


if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print(f"\nSimulating user providing feedback for the {Interrupt_Object.value[0]['action_request']['action']} tool call...")
    for chunk in graph.stream(Command(resume=[{"type": "response", "args": "Please schedule this for 30 minutes instead of 45 minutes, and I prefer afternoon meetings after 2pm."}]), config=thread_config_5):
        # Inspect interrupt object if present
        if '__interrupt__' in chunk:
            Interrupt_Object = chunk['__interrupt__'][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")


if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print(f"\nSimulating user accepting the {Interrupt_Object.value[0]['action_request']} tool call...")
    for chunk in graph.stream(Command(resume=[{"type": "accept"}]), config=thread_config_5):
        # Inspect interrupt object if present
        if '__interrupt__' in chunk:
            Interrupt_Object = chunk['__interrupt__'][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")


if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print(f"\nSimulating user providing feedback for the {Interrupt_Object.value[0]['action_request']['action']} tool call...")
    for chunk in graph.stream(Command(resume=[{"type": "response", "args": "Shorter and less formal. Include a closing statement about looking forward to the meeting!"}]), config=thread_config_5):
        # Inspect response_agent most recent message
        if 'response_agent' in chunk:
            chunk['response_agent']['messages'][-1].pretty_print()
        # Inspect interrupt object if present
        if '__interrupt__' in chunk:
            Interrupt_Object = chunk['__interrupt__'][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")


if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print(f"\nSimulating user accepting the {Interrupt_Object.value[0]['action_request']} tool call...")
    Interrupt_Object = None

    for chunk in graph.stream(
        Command(resume=[{"type": "accept"}]),
        config=thread_config_5,
    ):
        if "__interrupt__" in chunk:
            Interrupt_Object = chunk["__interrupt__"][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")

state = graph.get_state(thread_config_5)
for m in state.values["messages"]:
    m.pretty_print()


email_input_respond = {
    "to": "Lance Martin <lance@company.com>",
    "author": "Partner <partner@home.com>",
    "subject": "Dinner?",
    "email_thread": "Hey, do you want italian or indian tonight?",
}

checkpointer = InMemorySaver()
graph = overall_workflow.compile(checkpointer=checkpointer)
print_mermaid(graph, "graph")

thread_id_6 = uuid.uuid4()
thread_config_6 = {"configurable": {"thread_id": thread_id_6}}

Interrupt_Object = None

print("Running the graph until the first interrupt...")

for chunk in graph.stream(
    {"email_input": email_input_respond},
    config=thread_config_6,
):
    if "__interrupt__" in chunk:
        Interrupt_Object = chunk["__interrupt__"][0]
        print("\nINTERRUPT OBJECT:")
        print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")

if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print("\nSimulating user answering the Question tool...")

    Interrupt_Object = None

    for chunk in graph.stream(
        Command(
            resume=[
                {
                    "type": "response",
                    "args": "Let's do indian."
                }
            ]
        ),
        config=thread_config_6,
    ):
        if "__interrupt__" in chunk:
            Interrupt_Object = chunk["__interrupt__"][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")

if Interrupt_Object is None:
    print("\n(No interrupt pending - the previous run may have completed without pausing. Skipping this resume step.)")
else:
    print(f"\nSimulating user accepting the {Interrupt_Object.value[0]['action_request']} tool call...")

    Interrupt_Object = None

    for chunk in graph.stream(
        Command(resume=[{"type": "accept"}]),
        config=thread_config_6,
    ):
        if "response_agent" in chunk:
            chunk["response_agent"]["messages"][-1].pretty_print()

        if "__interrupt__" in chunk:
            Interrupt_Object = chunk["__interrupt__"][0]
            print("\nINTERRUPT OBJECT:")
            print(f"Action Request: {Interrupt_Object.value[0]['action_request']}")

state = graph.get_state(thread_config_6)

for m in state.values["messages"]:
    m.pretty_print()


if __name__ == "__main__":
# noop entry to ensure file executes cleanly when run
    pass
