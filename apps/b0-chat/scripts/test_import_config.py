"""Offline guards: no database connection, API calls or credentials."""
import unittest
from import_corpus import verified_cloud_uri

class ImportTargetTests(unittest.TestCase):
    def test_same_project_session_pooler_uses_tls(self):
        uri='postgresql://postgres.projectref:fixture-password@aws-0-example.pooler.supabase.com:5432/postgres'
        self.assertTrue(verified_cloud_uri(uri,'https://projectref.supabase.co').endswith('sslmode=require'))

    def test_other_project_and_transaction_pooler_are_rejected(self):
        for uri in ('postgresql://postgres.other:fixture-password@aws-0-example.pooler.supabase.com:5432/postgres',
                    'postgresql://postgres.projectref:fixture-password@aws-0-example.pooler.supabase.com:6543/postgres',
                    'postgresql://postgres:fixture-password@db.projectref.supabase.co:5432/raglab',
                    'postgresql://postgres:fixture-password@db.projectref.supabase.co:5432/postgres?sslmode=disable'):
            with self.subTest(uri=uri),self.assertRaises(ValueError):
                verified_cloud_uri(uri,'https://projectref.supabase.co')

if __name__=='__main__': unittest.main()
