"""Accept a timeout reconnect notice only inside an otherwise verified completed turn."""
import re
import types

def install():
    import harness_ablation_agent as agent
    original=agent.completed_visual_result
    if getattr(original,'completed_timeout_notice_fix',False):return
    class TransportRegex:
        def __getattr__(self,name):return getattr(re,name)
        def fullmatch(self,pattern,string,*args,**kwargs):
            # Only this completion parser calls the reconnect expression. Its
            # final turn, saved JSON and invocation checks remain mandatory.
            if pattern.startswith(r'Reconnecting\.\.\. ') and string=='Reconnecting... waiting for network (Connection failed: error sending request)':
                return re.fullmatch(re.escape(string),string)
            if pattern==r'Reconnecting\.\.\. \d+/\d+ \(stream disconnected before completion: .+\)':
                pattern=r'Reconnecting\.\.\. \d+/\d+ \((?:stream disconnected before completion: .+|request timed out|workspace routing discovery (?:failed|timed out))\)'
            return re.fullmatch(pattern,string,*args,**kwargs)
    # Keep every original completion, no-tool, saved-JSON and model-identity check.
    # A copied globals dictionary changes only this function's narrow regex gate.
    namespace=dict(original.__globals__,re=TransportRegex())
    fixed=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    fixed.completed_timeout_notice_fix=True
    agent.completed_visual_result=fixed
