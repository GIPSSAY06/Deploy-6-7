from django.contrib import admin
from django.urls import path
from myapp import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.home, name='home'),
    path('codigo6/', views.codigo6, name='codigo6'),
    path('codigo7/', views.codigo7, name='codigo7'),
    path('codigo8/', views.codigo8, name='codigo8'),
    path('codigo9/', views.codigo9, name='codigo9'),
    path('codigo10/', views.codigo10, name='codigo10'),
]