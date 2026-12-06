class ConversationService:

    @staticmethod
    def _append_message(session, role: str, text: str):
        session.history.append({
            "role": role,
            "content": text,
        })
        overflow = len(session.history) - session.max_history_messages
        if overflow > 0:
            del session.history[:overflow]

    def add_user_message(
        self,
        session,
        text: str,
    ):
        self._append_message(session, "user", text)

    def add_assistant_message(
        self,
        session,
        text: str,
    ):
        self._append_message(session, "assistant", text)

    def get_history(self, session):
        return session.history
