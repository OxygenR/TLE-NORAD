from skyfield.api import load, EarthSatellite, Topos
from skyfield import almanac
import numpy as np
from shapely.geometry import Polygon, Point, MultiPolygon
import geopandas as gpd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PatchCollection
import pyvista as pv
import os
from tqdm import tqdm


satellite = None
aoi = None
ts = load.timescale()


def initialize_parameters():
    # Инициализация параметров
    global satellite, aoi

    # Актуальные TLE данные для МКС
    tle = [
        "ISS (ZARYA)",
        "1 25544U 98067A   24071.53405046  .00020137  00000-0  29108-3 0  9990",
        "2 25544  51.6403  55.2216 0003509 334.7785 143.0418 15.49891385436952"
    ]
    satellite = EarthSatellite(tle[1], tle[2], tle[0])

    # Область интереса
    aoi = {
        'min_lon': -74.3, 'max_lon': -73.3,
        'min_lat': 40.5, 'max_lat': 41.5,
        'name': "Нью-Йорк"
    }

    # Параметры съемки
    sensor_params = {
        'view_angle': 45,
        'resolution': 10,
        'color': '#FF4500'
    }

    return satellite, aoi, sensor_params


def create_aoi_geometry(aoi):
    """полигона области интереса"""
    return Polygon([
        (aoi['min_lon'], aoi['min_lat']),
        (aoi['min_lon'], aoi['max_lat']),
        (aoi['max_lon'], aoi['max_lat']),
        (aoi['max_lon'], aoi['min_lat'])
    ])


def calculate_footprint(satellite, t, sensor_params):

    geocentric = satellite.at(t)
    subpoint = geocentric.subpoint()

    # Расчет высоты и ширины
    altitude_km = np.linalg.norm(geocentric.position.km) - 6371
    swath_km = 2 * altitude_km * np.tan(np.radians(sensor_params['view_angle'] / 2))
    distance_deg = swath_km / 111.32  # Градусы

    # Создание полигона покрытия
    footprint = Polygon([
        (subpoint.longitude.degrees - distance_deg, subpoint.latitude.degrees - distance_deg),
        (subpoint.longitude.degrees - distance_deg, subpoint.latitude.degrees + distance_deg),
        (subpoint.longitude.degrees + distance_deg, subpoint.latitude.degrees + distance_deg),
        (subpoint.longitude.degrees + distance_deg, subpoint.latitude.degrees - distance_deg)
    ])

    return footprint, (subpoint.longitude.degrees, subpoint.latitude.degrees), altitude_km


def analyze_passes(satellite, aoi_polygon, sensor_params, start_date, end_date, time_step=300):

    ts = load.timescale()
    start_time = ts.utc(*start_date)
    end_time = ts.utc(*end_date)
    passes = []

    with tqdm(total=int((end_time.tt - start_time.tt) * 86400 / time_step), desc="Анализ пролетов") as pbar:
        current_time = start_time
        while current_time.tt < end_time.tt:
            geocentric = satellite.at(current_time)
            subpoint = geocentric.subpoint()
            lon, lat = subpoint.longitude.degrees, subpoint.latitude.degrees

            if (aoi['min_lon'] <= lon <= aoi['max_lon'] and
                    aoi['min_lat'] <= lat <= aoi['max_lat']):

                try:
                    footprint, pos, alt = calculate_footprint(satellite, current_time, sensor_params)
                    intersection = aoi_polygon.intersection(footprint)

                    if not intersection.is_empty:
                        coverage = intersection.area / aoi_polygon.area
                        passes.append({
                            'time': current_time.utc_datetime(),
                            'position': pos,
                            'altitude': alt,
                            'coverage': coverage,
                            'footprint': footprint,
                            'intersection': intersection,
                            'full_coverage': coverage >= 0.95
                        })
                except Exception as e:
                    print(f"\nОшибка: {e}")

            current_time = ts.tt_jd(current_time.tt + time_step / 86400)
            pbar.update(1)

    return passes


def create_visualization(passes, aoi_polygon, sensor_params):
    
    if not passes:
        print("Нет данных")
        return

    try:
        plt.style.use('default')
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.linestyle'] = ':'
        plt.rcParams['grid.alpha'] = 0.7

        fig, ax = plt.subplots(figsize=(14, 10))

        aoi_color = '#1E90FF'
        coverage_color = '#FF4500'

        aoi_patch = patches.Polygon(
            np.array(aoi_polygon.exterior.coords),
            closed=True,
            edgecolor=aoi_color,
            facecolor=aoi_color,
            alpha=0.2,
            linewidth=2,
            label=f"{aoi['name']} (область интереса)"
        )
        ax.add_patch(aoi_patch)

        legend_handles = []

        if passes:
            first_pass = passes[0]
            if isinstance(first_pass['intersection'], MultiPolygon):
                geom = first_pass['intersection'].geoms[0]
                poly = patches.Polygon(
                    np.array(geom.exterior.coords),
                    closed=True,
                    facecolor=coverage_color,
                    edgecolor=coverage_color,
                    alpha=0.3,
                    linewidth=1,
                    label='Зона покрытия'
                )
            else:
                poly = patches.Polygon(
                    np.array(first_pass['intersection'].exterior.coords),
                    closed=True,
                    facecolor=coverage_color,
                    edgecolor=coverage_color,
                    alpha=0.3,
                    linewidth=1,
                    label='Зона покрытия'
                )
            legend_handles.append(poly)
            ax.add_patch(poly)

        coverage_patches = []
        for p in passes:
            if isinstance(p['intersection'], MultiPolygon):
                for geom in p['intersection'].geoms:
                    coverage_patches.append(patches.Polygon(
                        np.array(geom.exterior.coords),
                        closed=True,
                        facecolor=coverage_color,
                        edgecolor=coverage_color,
                        alpha=0.3,
                        linewidth=1
                    ))
            else:
                coverage_patches.append(patches.Polygon(
                    np.array(p['intersection'].exterior.coords),
                    closed=True,
                    facecolor=coverage_color,
                    edgecolor=coverage_color,
                    alpha=0.3,
                    linewidth=1
                ))

        coverage_collection = PatchCollection(
            coverage_patches,
            facecolor=coverage_color,
            edgecolor=coverage_color,
            alpha=0.3,
            linewidth=1
        )
        ax.add_collection(coverage_collection)

        if passes:
            centers = np.array([p['position'] for p in passes])
            center_dots = ax.scatter(
                centers[:, 0], centers[:, 1],
                color='red',
                s=50,
                label='Центр покрытия',
                zorder=3
            )
            legend_handles.append(center_dots)

        ax.set_xlabel('Долгота (°)', fontsize=12)
        ax.set_ylabel('Широта (°)', fontsize=12)
        ax.set_title(
            f"Карта покрытия {aoi['name']}\n"
            f"Период: {passes[0]['time'].strftime('%d.%m.%Y')} - {passes[-1]['time'].strftime('%d.%m.%Y')}",
            fontsize=14,
            pad=20
        )

        ax.legend(handles=legend_handles, loc='upper right', fontsize=10)

        os.makedirs('results', exist_ok=True)
        output_path = f"results/coverage_map_{aoi['name'].replace(' ', '_')}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nВизуализация успешно сохранена:\n{os.path.abspath(output_path)}")
        plt.close()

    except Exception as e:
        print(f"\nОшибка при создании визуализации: {str(e)}")
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            x, y = aoi_polygon.exterior.xy
            ax.plot(x, y, 'b-', label='Область интереса')
            for p in passes:
                if p['intersection']:
                    if isinstance(p['intersection'], MultiPolygon):
                        for geom in p['intersection'].geoms:
                            x, y = geom.exterior.xy
                            ax.plot(x, y, 'r-', label='Зона покрытия' if not ax.lines else "")
                    else:
                        x, y = p['intersection'].exterior.xy
                        ax.plot(x, y, 'r-', label='Зона покрытия' if not ax.lines else "")
            ax.legend()
            plt.savefig('results/coverage_simple.png')
            plt.close()
            print("Создана упрощенная версия визуализации")
        except Exception as e:
            print(f"Не удалось создать упрощенную визуализацию: {str(e)}")



def export_results(passes, aoi_polygon):
    """Экспорт результатов в различные форматы"""
    if not passes:
        return

    # GeoDataFrame для GIS форматов
    gdf = gpd.GeoDataFrame(
        [{
            'time': p['time'].strftime('%Y-%m-%d %H:%M:%S'),
            'lon': p['position'][0],
            'lat': p['position'][1],
            'alt_km': round(p['altitude'], 2),
            'coverage': round(p['coverage'] * 100, 1),
            'full_cov': p['full_coverage']
        } for p in passes],
        geometry=[p['intersection'] for p in passes],
        crs='EPSG:4326'
    )

    os.makedirs('results', exist_ok=True)
    gdf.to_file('results/coverage.shp')
    gdf.to_file('results/coverage.geojson', driver='GeoJSON')

    gdf.drop(columns='geometry').to_csv('results/coverage_report.csv', index=False)


def main():
    global satellite, aoi, ts

    satellite, aoi, sensor_params = initialize_parameters()
    aoi_polygon = create_aoi_geometry(aoi)
    load('de421.bsp')

    start_date = (2024, 1, 1)
    end_date = (2025, 1, 31)

    print(f"Анализ пролетов над {aoi['name']}...")
    passes = analyze_passes(satellite, aoi_polygon, sensor_params, start_date, end_date)

    if passes:
        print(f"\nНайдено пролетов: {len(passes)}")
        print(f"Первый пролет: {passes[0]['time']}")
        print(f"Последний пролет: {passes[-1]['time']}")
        print(f"Полных покрытий: {sum(p['full_coverage'] for p in passes)}")

        create_visualization(passes, aoi_polygon, sensor_params)
        export_results(passes, aoi_polygon)
        print("\nРезультаты сохранены в папке 'results'")
    else:
        print("Нет пролетов над указанной областью")


if __name__ == "__main__":
    main()