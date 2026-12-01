# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0
from util import load_manager_and_model

manager = load_manager_and_model()
manager.inference_console(recall_threshold_overrides={"nsubj": 95, "obj": 95})
