{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}
   :ignore-module-all:

{# Document re-exports at their defining module. Keep recursion on module
   pages when a public function has the same name as its module. #}
{% if modules %}
.. rubric:: Modules

.. autosummary::
   :toctree:
   :recursive:
   :template: subpackage.rst

{% for item in modules %}
   {{ item }}
{% endfor %}
{% endif %}
