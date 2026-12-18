"""Pruebas de regresión para las rutas públicas de la aplicación."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from django.core.cache import cache
from django.test import Client, TestCase

from proyecto.ml.constants import NO_HAND_LABEL, PREDICTION_THRESHOLD
from proyecto.ml.hand_detector import compute_landmark_feature_vector
from proyecto.ml.sequence_dataset import build_sequence_features
from proyecto.ml.utils import build_action_token, pretty_label, resolve_prediction_action


class CameraPredictTests(TestCase):
    def setUp(self):
        cache.clear()
        self.client = Client()

    def test_rechaza_solicitudes_no_post(self):
        response = self.client.get('/camera_predict/')

        self.assertEqual(response.status_code, 405)

    def test_rechaza_contenido_que_no_es_json(self):
        response = self.client.post(
            '/camera_predict/', data='imagen', content_type='text/plain'
        )

        self.assertEqual(response.status_code, 415)

    def test_rechaza_json_invalido_sin_cargar_modelos(self):
        response = self.client.post(
            '/camera_predict/',
            data='no es json',
            content_type='application/json',
        )

        self.assertEqual(response.status_code, 400)

    def test_requiere_csrf(self):
        csrf_client = Client(enforce_csrf_checks=True)
        response = csrf_client.post(
            '/camera_predict/',
            data=json.dumps({'image': 'abc'}),
            content_type='application/json',
        )

        self.assertEqual(response.status_code, 403)

    def test_pagina_principal_entrega_cookie_csrf(self):
        csrf_client = Client(enforce_csrf_checks=True)

        response = csrf_client.get('/')

        self.assertEqual(response.status_code, 200)
        self.assertIn('csrftoken', response.cookies)

    @patch('proyecto.views.get_or_train_landmark_model')
    @patch('proyecto.views.get_or_train_image_model')
    @patch('proyecto.views.predict_camera_image')
    def test_responde_prediccion_valida(
        self,
        predict_camera_image,
        get_image_model,
        get_landmark_model,
    ):
        predict_camera_image.return_value = (
            'A',
            0.95,
            {
                'hand_detected': True,
                'preprocess_mode': 'mediapipe-landmarks',
                'prediction_mode': 'hybrid-landmarks-image',
            },
        )
        response = self.client.post(
            '/camera_predict/',
            data=json.dumps({'image': 'imagen-simulada'}),
            content_type='application/json',
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['raw_label'], 'A')
        get_image_model.assert_called_once()
        get_landmark_model.assert_called_once()


class DynamicSequenceTests(TestCase):
    def test_endpoint_rechaza_solicitudes_no_post(self):
        response = self.client.get('/sequence_predict/')

        self.assertEqual(response.status_code, 405)

    def test_endpoint_rechaza_secuencia_vacia(self):
        response = self.client.post(
            '/sequence_predict/',
            data=json.dumps({'frames': []}),
            content_type='application/json',
        )

        self.assertEqual(response.status_code, 400)

    @patch('proyecto.views.DYNAMIC_MODEL_PATH')
    def test_endpoint_informa_modelo_no_entrenado(self, dynamic_model_path):
        dynamic_model_path.exists.return_value = False
        response = self.client.post(
            '/sequence_predict/',
            data=json.dumps({'frames': [[[0.0, 0.0, 0.0]] * 21]}),
            content_type='application/json',
        )

        self.assertEqual(response.status_code, 503)

    def test_conserva_trayectoria_y_normaliza_ventana(self):
        sequence = np.zeros((8, 21, 3), dtype='float32')
        sequence[:, 0, 0] = np.linspace(0.0, 1.0, 8)
        sequence[:, 1, 1] = 1.0

        features, mask = build_sequence_features(sequence)

        self.assertEqual(features.shape, (32, 69))
        self.assertEqual(mask.shape, (32,))
        self.assertTrue(np.any(np.abs(features[:, 63:66]) > 0.0))
        self.assertTrue(np.any(np.abs(features[:, 66:69]) > 0.0))

    def test_rechaza_forma_de_landmarks_invalida(self):
        with self.assertRaises(ValueError):
            build_sequence_features(np.zeros((10, 20, 3), dtype='float32'))


class CameraPredictLimitsTests(TestCase):
    def setUp(self):
        cache.clear()

    def test_limita_frecuencia_de_solicitudes(self):
        codes = [
            self.client.post('/camera_predict/', data='{}', content_type='application/json').status_code
            for _ in range(12)
        ]

        self.assertEqual(codes[:10], [400] * 10)
        self.assertEqual(codes[10:], [429, 429])

    def test_rechaza_cuerpo_demasiado_grande(self):
        body = json.dumps({'image': 'a' * (5 * 1024 * 1024)})
        response = self.client.post('/camera_predict/', data=body, content_type='application/json')

        self.assertIn(response.status_code, (400, 413))

    def test_rechaza_base64_invalido(self):
        response = self.client.post(
            '/camera_predict/',
            data=json.dumps({'image': 'data:image/png;base64,@@no-es-base64@@'}),
            content_type='application/json',
        )

        self.assertEqual(response.status_code, 400)


class PredictionActionTests(TestCase):
    def test_letra_con_confianza_suficiente_se_agrega(self):
        self.assertEqual(resolve_prediction_action('A', 0.9), 'append')
        self.assertEqual(build_action_token('A', 0.9), 'A')

    def test_confianza_baja_se_ignora(self):
        self.assertEqual(resolve_prediction_action('A', PREDICTION_THRESHOLD - 0.01), 'ignore')
        self.assertEqual(build_action_token('A', PREDICTION_THRESHOLD - 0.01), '')

    def test_clases_especiales_generan_acciones(self):
        self.assertEqual(resolve_prediction_action('space', 0.9), 'space')
        self.assertEqual(build_action_token('space', 0.9), ' ')
        self.assertEqual(resolve_prediction_action('del', 0.9), 'delete')
        self.assertEqual(build_action_token('del', 0.9), '')

    def test_sin_mano_se_ignora(self):
        self.assertEqual(resolve_prediction_action(NO_HAND_LABEL, 1.0, hand_detected=False), 'ignore')
        self.assertEqual(pretty_label(NO_HAND_LABEL), 'SIN MANO')


class LandmarkFeatureTests(TestCase):
    @staticmethod
    def _hand(points):
        return [SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in points]

    def _sample_points(self):
        rng = np.random.default_rng(7)
        points = rng.uniform(0.3, 0.7, size=(21, 3)).astype('float32')
        points[0] = [0.5, 0.8, 0.0]   # muñeca
        points[9] = [0.5, 0.5, 0.0]   # MCP del dedo medio, por encima de la muñeca
        return points

    def test_vector_tiene_63_valores_y_escala_unitaria(self):
        vector = compute_landmark_feature_vector(self._hand(self._sample_points()))

        self.assertEqual(vector.shape, (63,))
        self.assertAlmostEqual(float(np.max(np.linalg.norm(vector.reshape(21, 3), axis=1))), 1.0, places=5)

    def test_es_invariante_a_traslacion_y_escala(self):
        points = self._sample_points()
        moved = points.copy()
        moved = moved * 0.5          # misma mano, más lejos de la cámara
        moved[:, :2] += 0.2          # y desplazada en la imagen

        original = compute_landmark_feature_vector(self._hand(points))
        transformed = compute_landmark_feature_vector(self._hand(moved))

        np.testing.assert_allclose(original, transformed, atol=1e-5)

    def test_rechaza_mano_incompleta(self):
        self.assertIsNone(compute_landmark_feature_vector(self._hand(self._sample_points()[:20])))
