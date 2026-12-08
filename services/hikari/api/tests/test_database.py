import unittest

from api.database import DatabaseSettings


class DatabaseTests(unittest.TestCase):
    def test_url_preserves_special_characters_in_credentials(self):
        settings = DatabaseSettings(
            _env_file=None,
            user="user@name",
            password="p@ss:/%word",
        )
        self.assertEqual(settings.url.username, "user@name")
        self.assertEqual(settings.url.password, "p@ss:/%word")
        self.assertNotIn("p@ss:/%word", repr(settings))
