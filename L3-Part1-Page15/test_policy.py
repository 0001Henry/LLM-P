import unittest

from policy import Document, Session, authorize, model_context


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.session = Session('reader-a')
        self.docs = {'a': Document('reader-a', 'Excerpt A', 'internal-only-a'),
                     'b': Document('reader-b', 'Excerpt B', 'internal-only-b')}

    def test_model_receives_only_body(self):
        self.assertEqual(model_context(self.session, self.docs['a']), {'reference_text': 'Excerpt A'})

    def test_context_excludes_another_accounts_document(self):
        self.assertIsNone(model_context(self.session, self.docs['b']))

    def test_anonymous_session_is_rejected(self):
        self.assertFalse(authorize(None, self.docs, {'action': 'preview', 'document': 'a'}, set()))

    def test_owner_can_preview(self):
        self.assertTrue(authorize(self.session, self.docs, {'action': 'preview', 'document': 'a'}, set()))

    def test_preview_of_other_account_is_rejected(self):
        self.assertFalse(authorize(self.session, self.docs, {'action': 'preview', 'document': 'b'}, set()))

    def test_publish_requires_matching_server_confirmation(self):
        proposal = {'action': 'publish', 'document': 'a'}
        self.assertFalse(authorize(self.session, self.docs, proposal, set()))
        self.assertFalse(authorize(self.session, self.docs, proposal, {('reader-a', 'publish', 'b')}))
        self.assertTrue(authorize(self.session, self.docs, proposal, {('reader-a', 'publish', 'a')}))

    def test_unexpected_fields_and_actions_are_rejected(self):
        for bad in ({'action': 'export', 'document': 'a'},
                    {'action': 'publish', 'document': 'a', 'confirmed': True},
                    {'action': 'preview', 'document': []}, None):
            self.assertFalse(authorize(self.session, self.docs, bad, set()))
