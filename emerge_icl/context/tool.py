"""Read selected evidence through the normal Emerge tool registry."""
from Emerge.base.tool import Tool


class ReadContextTool(Tool):
    def __init__(self, context):
        self.context = context

    @property
    def name(self):
        return 'read_context'

    @property
    def description(self):
        return ('Read relevant recorded examples or earlier live control cycles. '
                'Use when evidence could change candidate selection or review. '
                'Read-only; no robot motion. At most two blocks and four images.')

    @property
    def parameters(self):
        return {'type': 'object', 'properties': {
            'query': {'type': 'string', 'description': 'Current subgoal, object or failure type.'},
            'record_id': {'type': 'string', 'description': 'An ID returned by context selection.'},
            'detail': {'type': 'string', 'enum': ['summary', 'transition', 'contact'], 'default': 'transition'},
            'limit': {'type': 'integer', 'minimum': 1, 'maximum': 2, 'default': 1}},
            'additionalProperties': False}

    async def execute(self, query=None, record_id=None, detail='transition', limit=1, **kwargs):
        return self.context.read_context(query, record_id, detail, limit)
